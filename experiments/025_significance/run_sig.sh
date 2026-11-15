#!/usr/bin/env bash
# Paired bootstrap tests for the 3-pass results. Runs the comparisons in parallel.
set -u
WT="C:/Users/Gaurav/.local/share/openresearch/worktrees/6397a0af-3728-4908-8743-3795d88b9d64/chat_ad3e9cca-bd63-4b19-890e-ab3de89b0e2b"
S="C:/Users/Gaurav/AppData/Local/Temp/claude/b43e9300952589b7/d316554e-13c8-478a-8f8d-10267f9c7529/scratchpad/sig"
L="C:/Users/Gaurav/.local/share/openresearch/run-logs"
PY="C:/Users/Gaurav/AppData/Local/Programs/Python/Python312/python.exe"
mkdir -p "$S"
cd "$WT"
git show wip/round4-prep:tools/compare_runs.py > "$S/compare_runs.py"
git show wip/round4-prep:data/cv019/verses.tsv > "$S/sattasai.tsv"
git show wip/round4-prep:data/cv_utt/verses.tsv > "$S/utt.tsv"
cmp() {  # name logA logB verses
  uv run --python "$PY" --isolated --no-project --with sacrebleu python -I "$S/compare_runs.py" \
    "$L/$2.log" "$L/$3.log" --verses "$4" --samples 1000 2>/dev/null > "$S/$1.txt"
}
cmp sattasai_3pass_vs_1pass_seed42 8230ad5c-41a7-4fdc-a458-ee72e150abaa 16528b76-3c8b-4bc4-94de-8a10b131ffc2 "$S/sattasai.tsv" &
cmp sattasai_3pass_vs_1pass_seed1 3867de72-fafd-469a-942c-e64e6d13b2c3 1fa7cf74-5538-407e-89c5-063d353d385f "$S/sattasai.tsv" &
cmp sattasai_3pass_vs_hindi_baseline ddee19d6-9bc6-43af-a59d-8ad71e1cf861 16528b76-3c8b-4bc4-94de-8a10b131ffc2 "$S/sattasai.tsv" &
cmp utt_3pass_vs_1pass_seed42 64c91236-6095-42cc-af68-7579956dfd2f 6838d919-f022-4b23-bb0d-1b0c454e8474 "$S/utt.tsv" &
cmp utt_3pass_vs_baseline f9157f79-8c0c-4aba-9447-2a519cc36bb1 6838d919-f022-4b23-bb0d-1b0c454e8474 "$S/utt.tsv" &
wait
for f in "$S"/*.txt; do echo "=== $(basename "$f" .txt)"; cat "$f"; done
