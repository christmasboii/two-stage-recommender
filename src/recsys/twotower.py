"""Two-tower retrieval model: one per cutoff, exact dot-product search.

The item tower turns an article's id embedding and attribute embeddings into a unit vector. The
user tower pools the item vectors of the customer's last purchases (recent ones weigh more), adds
an age embedding, and also returns a unit vector. Training is a softmax over the items of the same
batch, corrected for popular items being sampled more often (logQ).

Time rules: the vocabulary, the training pairs and every history use rows with ``t_dat < as_of``,
where ``as_of`` is ``cutoff(k)`` (or earlier, for the holdout measurement), and a training history
stops strictly before the day of the purchase it is asked to predict.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from recsys.config import Settings
from recsys.features import TOWER_PAIR_FEATURES

ATTRIBUTES = (
    "product_type_no",
    "colour_group_code",
    "department_no",
    "section_no",
    "garment_group_no",
    "index_code",
)
EPOCH_DAY = date(2000, 1, 1)  # days are stored as int32 counts from here


class CutoffMismatchError(ValueError):
    """The model was trained for a different cutoff than the week it is used for."""


@dataclass(frozen=True)
class TwoTowerConfig:
    window_days: int = 70  # training pairs and item vocabulary
    history_days: int = 365  # how far back a history may reach
    history_len: int = 20
    half_life_days: float = 30.0
    dim: int = 64
    attr_dim: int = 16
    hidden: int = 128
    epochs: int = 4
    batch_size: int = 4096
    lr: float = 2e-3
    weight_decay: float = 1e-5
    temperature: float = 0.07
    # A training purchase this many days old counts half as much as one from the last day, so the
    # model follows what sells now. 0 gives every purchase the same weight.
    pair_half_life_days: float = 7.0
    id_dropout: float = 0.1  # hides ids in training so an unseen article works from attributes
    amp: bool = True  # bfloat16 on CUDA only
    seed: int | None = None  # None: settings.seed


def _day(d: date) -> int:
    return (d - EPOCH_DAY).days


# --------------------------------------------------------------------------- inputs


@dataclass
class History:
    """Purchases sorted by (cid, day, aid), in flat arrays instead of one padded row per pair."""

    cid: np.ndarray
    aid: np.ndarray
    day: np.ndarray

    def bounds(self, cids: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Slice [start, end) of each customer's purchases strictly before `days`."""
        key = (self.cid.astype(np.int64) << 20) + self.day
        base = cids.astype(np.int64) << 20
        start = np.searchsorted(key, base, side="left")
        end = np.searchsorted(key, base + days, side="left")
        return start.astype(np.int32), end.astype(np.int32)


@dataclass
class TrainingInputs:
    vocab_aids: np.ndarray  # sorted aids; vocabulary index i+1 is vocab_aids[i], 0 is "unknown"
    vocab_counts: np.ndarray
    attr_codes: np.ndarray  # [n_articles, n_attributes], 0 is "unknown"
    age_index: np.ndarray  # [n_customers], 0 is "unknown"
    history: History
    pair_cid: np.ndarray  # pairs are sorted by (cid, day, aid), so a day's basket is contiguous
    pair_aid: np.ndarray
    pair_day: np.ndarray
    hist_start: np.ndarray
    hist_end: np.ndarray
    basket_start: np.ndarray
    basket_len: np.ndarray


def _load_purchases(
    con: duckdb.DuckDBPyConnection, start: date, end: date, buyers_since: date | None = None
) -> dict[str, np.ndarray]:
    """Distinct (cid, day, aid) in [start, end), limited to `tt_cids` or to recent buyers."""
    if buyers_since is None:
        keep, args = "cid IN (SELECT cid FROM tt_cids)", []
    else:
        keep = "cid IN (SELECT cid FROM tx WHERE t_dat >= ? AND t_dat < ?)"
        args = [buyers_since, end]
    out = con.execute(
        f"""
        SELECT cid::INT AS cid, date_diff('day', DATE '{EPOCH_DAY}', t_dat)::INT AS day,
               aid::INT AS aid
        FROM tx WHERE t_dat >= ? AND t_dat < ? AND {keep}
        GROUP BY ALL ORDER BY cid, day, aid
        """,
        [start, end, *args],
    ).fetchnumpy()
    return {name: np.asarray(col, dtype=np.int32) for name, col in out.items()}


def _attribute_codes(con: duckdb.DuckDBPyConnection, vocab_aids: np.ndarray) -> np.ndarray:
    """Code every article's attributes using only values seen in the vocabulary."""
    frame = con.execute(f"SELECT aid, {', '.join(ATTRIBUTES)} FROM articles ORDER BY aid").df()
    aids = frame["aid"].to_numpy()
    if not np.array_equal(aids, np.arange(len(aids))):
        raise ValueError("articles.aid must be dense and start at 0")
    codes = np.zeros((len(frame), len(ATTRIBUTES)), dtype=np.int32)
    for j, name in enumerate(ATTRIBUTES):
        values = frame[name].astype("string").fillna("")
        known = pd.Index(sorted(values.iloc[vocab_aids].unique()))
        codes[:, j] = known.get_indexer(values) + 1  # absent -> -1 -> 0
    return codes


def _age_index(con: duckdb.DuckDBPyConnection) -> np.ndarray:
    out = con.execute(
        "SELECT cid, greatest(coalesce(age_bucket, -1), -1)::INT + 1 AS age FROM customers"
    ).fetchnumpy()
    cid = np.asarray(out["cid"], dtype=np.int64)
    index = np.zeros(int(cid.max()) + 1 if len(cid) else 0, dtype=np.int32)
    index[cid] = np.asarray(out["age"], dtype=np.int32)
    return index


def training_inputs(
    con: duckdb.DuckDBPyConnection, as_of: date, config: TwoTowerConfig
) -> TrainingInputs:
    """Everything the model is trained on, read from purchases before `as_of` only."""
    cur = con.cursor()
    try:
        window_start = as_of - timedelta(days=config.window_days)
        history_start = window_start - timedelta(days=config.history_days)
        rows = _load_purchases(cur, history_start, as_of, buyers_since=window_start)
        history = History(rows["cid"], rows["aid"], rows["day"])
        in_window = history.day >= _day(window_start)
        cid, aid, day = (a[in_window] for a in (history.cid, history.aid, history.day))
        if len(cid) == 0:
            raise ValueError(f"no purchases in the {config.window_days} days before {as_of}")

        _, end = history.bounds(cid, day)
        _, start = history.bounds(cid, np.maximum(day - config.history_days, 0))

        new_basket = np.ones(len(cid), dtype=bool)
        new_basket[1:] = (cid[1:] != cid[:-1]) | (day[1:] != day[:-1])
        first = np.flatnonzero(new_basket)
        sizes = np.diff(np.append(first, len(cid)))
        vocab_aids, counts = np.unique(aid, return_counts=True)
        return TrainingInputs(
            vocab_aids=vocab_aids.astype(np.int32),
            vocab_counts=counts.astype(np.int64),
            attr_codes=_attribute_codes(cur, vocab_aids),
            age_index=_age_index(cur),
            history=history,
            pair_cid=cid,
            pair_aid=aid,
            pair_day=day,
            hist_start=start,
            hist_end=end,
            basket_start=np.repeat(first, sizes).astype(np.int32),
            basket_len=np.repeat(sizes, sizes).astype(np.int32),
        )
    finally:
        cur.close()


# --------------------------------------------------------------------------- model


class TwoTower(nn.Module):
    """Both towers plus the lookup tables that map any aid to its vocabulary and attribute codes."""

    def __init__(
        self,
        config: TwoTowerConfig,
        cutoff: date,
        vocab_aids: np.ndarray,
        attr_codes: np.ndarray,
        n_ages: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.cutoff = cutoff
        self.log: list[dict[str, float]] = []
        vocab = torch.from_numpy(np.asarray(vocab_aids)).long()
        codes = torch.from_numpy(np.asarray(attr_codes)).long()
        id_index = torch.zeros(len(codes), dtype=torch.long)
        id_index[vocab] = torch.arange(1, len(vocab) + 1)
        self.register_buffer("vocab_aids", vocab)
        self.register_buffer("attr_codes", codes)
        self.register_buffer("id_index", id_index)

        self.id_emb = nn.Embedding(len(vocab) + 1, config.dim)
        self.attr_emb = nn.ModuleList(
            nn.Embedding(int(codes[:, j].max()) + 1, config.attr_dim) for j in range(codes.shape[1])
        )
        self.age_emb = nn.Embedding(n_ages, config.attr_dim)
        for emb in (self.id_emb, *self.attr_emb, self.age_emb):
            nn.init.normal_(emb.weight, std=0.05)
        self.item_mlp = nn.Sequential(
            nn.Linear(config.dim + config.attr_dim * codes.shape[1], config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, config.dim),
        )
        self.user_mlp = nn.Sequential(
            nn.Linear(config.dim + config.attr_dim, config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, config.dim),
        )
        self.no_history = nn.Parameter(torch.zeros(config.dim))

    def items(self, aids: torch.Tensor) -> torch.Tensor:
        ids = self.id_index[aids]
        if self.training and self.config.id_dropout > 0:
            ids = ids * (torch.rand(ids.shape, device=ids.device) >= self.config.id_dropout)
        codes = self.attr_codes[aids]
        parts = [self.id_emb(ids), *(emb(codes[:, j]) for j, emb in enumerate(self.attr_emb))]
        return F.normalize(self.item_mlp(torch.cat(parts, dim=1)).float(), dim=1)

    def users(
        self, hist_aids: torch.Tensor, weights: torch.Tensor, ages: torch.Tensor
    ) -> torch.Tensor:
        """`weights` [batch, history_len] sum to 1, or are all 0 for a customer with no history."""
        unique, inverse = torch.unique(hist_aids, return_inverse=True)
        # index_select, not `[inverse]`: the backward pass of advanced indexing adds up rows in
        # thread order on the CPU, so two runs with one seed would differ in the last digits.
        vectors = self.items(unique).index_select(0, inverse.flatten()).view(*inverse.shape, -1)
        pooled = (vectors * weights.unsqueeze(-1)).sum(1)
        cold = (weights.sum(1, keepdim=True) == 0).to(pooled.dtype)
        pooled = pooled + cold * self.no_history
        ages = torch.where(ages < self.age_emb.num_embeddings, ages, 0)
        extra = self.user_mlp(torch.cat([pooled, self.age_emb(ages)], dim=1))
        return F.normalize(pooled + extra.float(), dim=1)


class _HistoryLookup:
    """Reads padded, recency-weighted histories out of the flat arrays, on the model's device."""

    def __init__(self, history: History, config: TwoTowerConfig, device: torch.device) -> None:
        pad = np.zeros(1 if len(history.aid) == 0 else 0, dtype=np.int32)
        self.aid = torch.from_numpy(np.concatenate([history.aid, pad])).to(device)
        self.day = torch.from_numpy(np.concatenate([history.day, pad])).to(device)
        self.half_life = config.half_life_days
        self.steps = torch.arange(1, config.history_len + 1, device=device)

    def __call__(self, start: torch.Tensor, end: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = end.long().unsqueeze(1) - self.steps  # newest first
        real = pos >= start.long().unsqueeze(1)
        pos = pos.clamp(min=0)
        day = self.day[pos]
        # Weights are normalised, so ages can be counted from the newest purchase.
        weight = torch.pow(0.5, (day[:, :1] - day).float() / self.half_life) * real
        weight = weight / weight.sum(1, keepdim=True).clamp(min=1e-12)
        return torch.where(real, self.aid[pos], 0).long(), weight


def false_negative_mask(
    targets: torch.Tensor,
    basket_start: torch.Tensor,
    basket_len: torch.Tensor,
    pair_aid: torch.Tensor,
) -> torch.Tensor:
    """True at [i, j] when row j's item is no negative for row i, although i != j.

    That is any item customer i bought on the target day, which covers a repeat of the target item
    in the batch and the rest of the day's basket, whoever's row put the item in the batch.
    """
    n = len(targets)
    unique, column = torch.unique(targets, return_inverse=True)
    lens = basket_len.long()
    rows = torch.repeat_interleave(torch.arange(n, device=targets.device), lens)
    offset = torch.arange(len(rows), device=targets.device) - (lens.cumsum(0) - lens)[rows]
    bought = pair_aid[basket_start.long()[rows] + offset].to(unique.dtype)
    where = torch.searchsorted(unique, bought).clamp(max=len(unique) - 1)
    hit = unique[where] == bought
    in_basket = torch.zeros(n, len(unique), dtype=torch.bool, device=targets.device)
    in_basket[rows[hit], where[hit]] = True
    mask = in_basket[:, column]
    return mask.fill_diagonal_(False)


# --------------------------------------------------------------------------- training


def _pair_weights(pair_day: np.ndarray, as_of: date, config: TwoTowerConfig) -> np.ndarray:
    """Loss weight of each training purchase, 1 on average."""
    if config.pair_half_life_days <= 0:
        return np.ones(len(pair_day), dtype=np.float32)
    weight = 0.5 ** ((_day(as_of) - pair_day) / config.pair_half_life_days)
    return (weight / weight.mean()).astype(np.float32)


def _fit(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    as_of: date,
    device: str,
    config: TwoTowerConfig,
    verbose: bool = True,
) -> TwoTower:
    dev = torch.device(device)
    began = time.perf_counter()
    data = training_inputs(con, as_of, config)
    n = len(data.pair_aid)
    if verbose:
        print(
            f"two-tower as of {as_of}: {n:,} pairs, {len(data.vocab_aids):,} articles, "
            f"{len(data.history.aid):,} history rows, loaded in "
            f"{time.perf_counter() - began:.1f}s",
            flush=True,
        )
    seed = settings.seed if config.seed is None else config.seed
    torch.set_num_threads(min(torch.get_num_threads(), settings.threads))
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        n_ages = int(data.age_index.max(initial=0)) + 1
        model = TwoTower(config, as_of, data.vocab_aids, data.attr_codes, n_ages).to(dev)
        lookup = _HistoryLookup(data.history, config, dev)

        def put(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(a).to(dev)

        pair_aid = put(data.pair_aid)
        pair_age = put(data.age_index[data.pair_cid])
        pair_weight = put(_pair_weights(data.pair_day, as_of, config))
        start, end = put(data.hist_start), put(data.hist_end)
        basket_start, basket_len = put(data.basket_start), put(data.basket_len)
        share = data.vocab_counts / data.vocab_counts.sum()
        log_q = put(np.concatenate([[0.0], np.log(share)]).astype(np.float32))

        opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        per_epoch = -(-n // config.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, max(1, per_epoch * config.epochs), eta_min=config.lr * 0.05
        )
        use_amp = config.amp and dev.type == "cuda"
        shuffle = torch.Generator().manual_seed(seed)
        model.train()
        for epoch in range(1, config.epochs + 1):
            order = torch.randperm(n, generator=shuffle)
            total = torch.zeros((), device=dev)
            t0 = time.perf_counter()
            for step, idx in enumerate(order.split(config.batch_size), 1):
                idx = idx.to(dev)
                target = pair_aid[idx].long()
                amp = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
                with amp:
                    user = model.users(*lookup(start[idx], end[idx]), pair_age[idx].long())
                    item = model.items(target)
                logits = user.float() @ item.float().T / config.temperature
                logits = logits - log_q[model.id_index[target]]
                skip = false_negative_mask(target, basket_start[idx], basket_len[idx], pair_aid)
                logits = logits.masked_fill(skip, float("-inf"))
                each = F.cross_entropy(
                    logits, torch.arange(len(idx), device=dev), reduction="none"
                )
                loss = (each * pair_weight[idx]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                total += loss.detach() * len(idx)
                if verbose and step % 200 == 0:
                    print(
                        f"  epoch {epoch} step {step}/{per_epoch} loss {loss.item():.4f}",
                        flush=True,
                    )
            mean = total.item() / n
            seconds = time.perf_counter() - t0
            model.log.append({"epoch": epoch, "loss": mean, "seconds": round(seconds, 2)})
            if verbose:
                print(f"  epoch {epoch}/{config.epochs} loss {mean:.4f} {seconds:.1f}s", flush=True)
    return model.eval()


def checkpoint_path(settings: Settings, k: int) -> Path:
    return Path(settings.artifacts_dir) / f"twotower_w{k}.pt"


def train(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    k: int,
    device: str = "cpu",
    config: TwoTowerConfig | None = None,
    save: bool = True,
    verbose: bool = True,
) -> TwoTower:
    """Train on purchases before cutoff(k) and save `artifacts/twotower_w{k}.pt`."""
    config = config or TwoTowerConfig()
    model = _fit(con, settings, settings.cutoff(k), device, config, verbose)
    if save:
        path = checkpoint_path(settings, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "cutoff": model.cutoff.isoformat(),
                "config": asdict(config),
                "vocab_aids": model.vocab_aids.cpu(),
                "attr_codes": model.attr_codes.cpu(),
                "n_ages": model.age_emb.num_embeddings,
                "state": {name: t.cpu() for name, t in model.state_dict().items()},
                "log": model.log,
            },
            tmp,
        )
        os.replace(tmp, path)
    return model


def _check_cutoff(model_cutoff: date, settings: Settings, k: int) -> None:
    if model_cutoff != settings.cutoff(k):
        raise CutoffMismatchError(
            f"model was trained for cutoff {model_cutoff}, but week {k} needs {settings.cutoff(k)}"
        )


def load(settings: Settings, k: int, device: str = "cpu", path: Path | None = None) -> TwoTower:
    """Load the checkpoint for week k; raises CutoffMismatchError if it is for another cutoff."""
    saved = torch.load(path or checkpoint_path(settings, k), map_location="cpu", weights_only=True)
    cutoff = date.fromisoformat(saved["cutoff"])
    _check_cutoff(cutoff, settings, k)
    model = TwoTower(
        TwoTowerConfig(**saved["config"]),
        cutoff,
        saved["vocab_aids"].numpy(),
        saved["attr_codes"].numpy(),
        saved["n_ages"],
    )
    model.load_state_dict(saved["state"])
    model.log = saved["log"]
    return model.to(device).eval()


# --------------------------------------------------------------------------- search


def _customer_inputs(
    model: TwoTower, con: duckdb.DuckDBPyConnection, ids: np.ndarray
) -> tuple[History, np.ndarray, np.ndarray, np.ndarray]:
    """Purchases before the model's cutoff, each customer's slice of them, and their age index."""
    cur = con.cursor()
    try:
        cur.register("tt_cids", pd.DataFrame({"cid": ids}))
        since = model.cutoff - timedelta(days=model.config.history_days)
        rows = _load_purchases(cur, since, model.cutoff)
        ages = _age_index(cur)
        n_articles = cur.execute("SELECT count(*) FROM articles").fetchall()[0][0]
    finally:
        cur.close()
    if n_articles != len(model.id_index):
        raise ValueError("the model was trained on a different article table")
    history = History(rows["cid"], rows["aid"], rows["day"])
    start, end = history.bounds(ids, np.full(len(ids), _day(model.cutoff), dtype=np.int32))
    known = ids < len(ages)
    age = np.zeros(len(ids), dtype=np.int64)
    age[known] = ages[ids[known]]
    return history, start, end, age


@torch.inference_mode()
def _search(
    model: TwoTower,
    con: duckdb.DuckDBPyConnection,
    cids: Sequence[int] | np.ndarray,
    topn: int,
    batch_size: int,
) -> pd.DataFrame:
    """Best `topn` vocabulary items per customer, histories read up to the model's cutoff."""
    model.eval()
    dev = model.vocab_aids.device
    ids = np.unique(np.asarray(cids, dtype=np.int32))
    history, start, end, age = _customer_inputs(model, con, ids)
    lookup = _HistoryLookup(history, model.config, dev)
    items = torch.cat([model.items(part) for part in model.vocab_aids.split(8192)])
    topn = min(topn, len(items))
    aids_out = np.empty((len(ids), topn), dtype=np.int32)
    scores_out = np.empty((len(ids), topn), dtype=np.float32)
    for lo in range(0, len(ids), batch_size):
        part = slice(lo, lo + batch_size)
        hist, weight = lookup(
            torch.from_numpy(start[part]).to(dev), torch.from_numpy(end[part]).to(dev)
        )
        user = model.users(hist, weight, torch.from_numpy(age[part]).to(dev))
        score, index = (user @ items.T).topk(topn, dim=1)
        aids_out[part] = model.vocab_aids[index].cpu().numpy()
        scores_out[part] = score.cpu().numpy()
    return pd.DataFrame(
        {
            "cid": np.repeat(ids, topn),
            "aid": aids_out.ravel(),
            "score": scores_out.ravel(),
            "rank": np.tile(np.arange(1, topn + 1, dtype=np.int32), len(ids)),
        }
    )


def retrieve(
    model: TwoTower,
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    k: int,
    cids: Sequence[int] | np.ndarray,
    topn: int = 100,
    batch_size: int = 1024,
) -> pd.DataFrame:
    """Exact search: `(cid, aid, score, rank)`, rank from 1, nothing excluded.

    Rows are sorted by (cid, rank). `topn` is limited by the vocabulary size.
    """
    _check_cutoff(model.cutoff, settings, k)
    return _search(model, con, cids, topn, batch_size)


@torch.inference_mode()
def pair_scores(
    model: TwoTower,
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    k: int,
    pairs: pd.DataFrame,
    batch_size: int = 100_000,
    n_recent: int = 5,
) -> pd.DataFrame:
    """Score any (cid, aid) rows, in their order, whether or not the search returned them.

    `twotower_match` is the customer-item score, `twotower_like_newest` the likeness of the item to
    the customer's newest purchase, and `twotower_like_recent` the best likeness to the last
    `n_recent`. Likeness is null for a customer with no history.
    """
    _check_cutoff(model.cutoff, settings, k)
    model.eval()
    dev = model.vocab_aids.device
    ids, who = np.unique(pairs["cid"].to_numpy(np.int32), return_inverse=True)
    history, start, end, age = _customer_inputs(model, con, ids)
    lookup = _HistoryLookup(history, model.config, dev)
    users = [torch.empty(0, model.config.dim, device=dev)]
    for lo in range(0, len(ids), 1024):
        part = slice(lo, lo + 1024)
        hist, weight = lookup(
            torch.from_numpy(start[part]).to(dev), torch.from_numpy(end[part]).to(dev)
        )
        users.append(model.users(hist, weight, torch.from_numpy(age[part]).to(dev)))
    user = torch.cat(users)
    every = torch.arange(len(model.id_index), device=dev)
    item = torch.cat([model.items(part) for part in every.split(8192)])

    position = end[:, None] - np.arange(1, n_recent + 1)
    recent = np.full(position.shape, -1, dtype=np.int64)
    real = position >= start[:, None]
    recent[real] = history.aid[position[real]]
    last = torch.from_numpy(recent).to(dev)
    cid_at = torch.from_numpy(who.astype(np.int64)).to(dev)
    aids = torch.from_numpy(pairs["aid"].to_numpy(np.int64)).to(dev)
    out = np.empty((len(pairs), 3), dtype=np.float32)
    for lo in range(0, len(pairs), batch_size):
        part = slice(lo, lo + batch_size)
        vector, mine = item[aids[part]], last[cid_at[part]]
        like = (item[mine.clamp(min=0)] @ vector.unsqueeze(2)).squeeze(2)
        best = like.masked_fill(mine < 0, float("-inf")).amax(1)
        nothing = mine[:, 0] < 0
        columns = [
            (user[cid_at[part]] * vector).sum(1),
            like[:, 0].masked_fill(nothing, float("nan")),
            best.masked_fill(nothing, float("nan")),
        ]
        out[part] = torch.stack(columns, dim=1).cpu().numpy()
    return pd.DataFrame(out, columns=list(TOWER_PAIR_FEATURES), index=pairs.index)


def holdout_recall(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    k: int,
    device: str = "cpu",
    config: TwoTowerConfig | None = None,
    ns: Sequence[int] = (12, 50, 100),
    holdout_days: int = 7,
    max_customers: int = 50_000,
    verbose: bool = True,
) -> dict[str, object]:
    """Recall@N on the last `holdout_days` before cutoff(k); the label week is never read.

    A separate model is trained as of the start of those days. Recall is averaged over customers
    who bought in them (a seeded sample when there are more than `max_customers`), next to two
    references: the most sold articles of the 7 days before, and random picks (expected value).
    """
    config = config or TwoTowerConfig()
    cutoff = settings.cutoff(k)
    as_of = cutoff - timedelta(days=holdout_days)
    model = _fit(con, settings, as_of, device, config, verbose)
    truth = con.execute(
        "SELECT DISTINCT cid, aid FROM tx WHERE t_dat >= ? AND t_dat < ? ORDER BY cid, aid",
        [as_of, cutoff],
    ).df()
    buyers = truth["cid"].unique()
    if len(buyers) == 0:
        raise ValueError("no purchases in the holdout days")
    if len(buyers) > max_customers:
        rng = np.random.default_rng(settings.seed)
        buyers = np.sort(rng.choice(buyers, max_customers, replace=False))
        truth = truth[truth["cid"].isin(buyers)]
    popular = con.execute(
        "SELECT aid FROM tx WHERE t_dat >= ? AND t_dat < ? GROUP BY aid "
        "ORDER BY count(*) DESC, aid LIMIT ?",
        [as_of - timedelta(days=7), as_of, max(ns)],
    ).df()
    popular["pop_rank"] = np.arange(1, len(popular) + 1)

    parts = []
    for lo in range(0, len(buyers), 10_000):
        chunk = buyers[lo : lo + 10_000]
        found = _search(model, con, chunk, max(ns), 1024)
        wanted = truth[truth["cid"].isin(chunk)]
        parts.append(wanted.merge(found[["cid", "aid", "rank"]], on=["cid", "aid"], how="left"))
    joined = pd.concat(parts).merge(popular, on="aid", how="left")
    vocab = model.vocab_aids.cpu().numpy()
    in_vocab = joined["aid"].isin(vocab)

    def per_customer(hit: pd.Series) -> float:
        return float(hit.groupby(joined["cid"]).mean().mean())

    result: dict[str, object] = {
        "as_of": as_of.isoformat(),
        "until": cutoff.isoformat(),
        "customers": int(len(buyers)),
        "vocab": int(len(vocab)),
        "truth_in_vocab": per_customer(in_vocab.astype(float)),
        "two_tower": {n: per_customer((joined["rank"] <= n).astype(float)) for n in ns},
        "popularity": {n: per_customer((joined["pop_rank"] <= n).astype(float)) for n in ns},
        "random": {n: per_customer(in_vocab.astype(float)) * min(1.0, n / len(vocab)) for n in ns},
        "log": model.log,
    }
    if verbose:
        for n in ns:
            print(
                f"  recall@{n}: two-tower {result['two_tower'][n]:.4f}, "
                f"popularity {result['popularity'][n]:.4f}, random {result['random'][n]:.4f}",
                flush=True,
            )
    return result
