# Two-stage recommendation system

Read `DESIGN.md` before changing code. It holds the time split and the module contracts.

- Python: `.venv\Scripts\python.exe`. Tests: `.venv\Scripts\python.exe -m pytest -q`. Lint: `.venv\Scripts\python.exe -m ruff check .`
- Call the project "Two-stage recommendation system". Mention H&M only as the data source.
- Never commit raw data, derived per-customer data, models or keys. The dataset is for non-commercial and academic use.
- Only measured numbers go in the README. The test week (w0) decides nothing. `pipeline final` counts every scoring of it, and the README must state each one.
- The GPU is shared with other projects. Check `nvidia-smi` and running Python processes first, and never stop another project's job.
- Other projects on this computer are off limits: read or change only this folder.

## Lessons

Mistakes found while building, and the fix for each.
- DuckDB 2: `fetchone()` leaves the result open and a later `con.register(...)` on that connection raises `ResourceInUseException`. Use `fetchall()[0]`. Temp tables are not visible from `con.cursor()`.
- Windows: a DuckDB file that is open for writing cannot be copied or opened by another process. Open read-only, or snapshot before connecting.
- LightGBM: `Dataset.create_valid()` drops feature names and then fails on named categorical features. Build the validation set with `lgb.Dataset(..., reference=train, feature_name=..., categorical_feature=...)`.
- PyTorch: with a fixed seed, multi-threaded CPU training still differed in the last digits, because backward through `tensor[index]` adds rows in thread order. `index_select` made runs identical.
- Caches: put a fingerprint of the data in the cache key, or a rebuilt database silently reuses old results and can hide a leak.
- Leakage tests: also change a row the day before the cutoff and require a difference, or the test can pass without testing anything.
- Parallel agents share one scratchpad. Two builders both used `scale\` and one deleted it under the other. Use a uniquely named subfolder.
- Scored-once guard: it was first written after scoring, so a crash in between would have left the test week scored with no record. `final` now writes `reports/test_week_opened.json` before it reads the test week.
- Cache keys: the frame cache first covered SQL files but not the queries inside Python modules, so a code edit would have silently reused old frames. The keys now include the source of those modules.
- LightGBM model files: `write_text` on Windows turned `\n` into `\r\n`, and `lgb.Booster(model_file=...)` then rejects the file. Our own loader was not affected. Save with `newline="\n"`.
- Loss scale: the two-tower loss includes the logQ correction, so random guessing scores about 9.4 and not ln(4096) = 8.3. Judge the model by recall, not by the loss.
- Failed builds: `build` deleted the saved data report before checking that the raw files existed, and printed a traceback for a missing file. Check inputs before removing anything, and give expected errors one line and exit code 2.
- CSV headers: the load SQL names customer and transaction columns by position, so a renamed or reordered column loaded silently. `build` now compares the headers first.
- Choosing on two weeks: a setting that is better on the tuning week can be worse on the next one (more two-tower weight: +0.00035 on w1, -0.00021 on w2). Write the acceptance rule first, and check a second week before freezing.
- Stale tuning: `final` accepted a `tuning.json` made by older code and could have spent a look at the test week on the wrong settings. `tune` now stores a key of the method's code and `final` compares it.
- Counts in text: a commit message said 38 new features and the code had 30. Take counts from the code.
- Repeated scoring: `final_run<n>.json` is copied before the test week opens, so after a crash it equals `final.json`. Remove duplicates by run number.
- Freeze proof: the settings commit was only pushed after the second scoring, so GitHub's time cannot prove the order. Push the frozen settings before opening the test week.
- API start: only a missing model was handled, and a damaged one crashed the server. Any load failure now shows on `/health`, and the two-tower file must match its note.
- Tuning noise: a rerun with retrained retrieval models swapped the top two ranker settings (0.00001 apart) and moved the tree count from 792 to 766 for the winner. Do not read meaning into differences below about 0.0003 on one week.
