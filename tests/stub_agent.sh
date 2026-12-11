#!/usr/bin/env bash
# Stand-in for the coding agent in the framework self-test: runs inside the same sandbox and follows the planning
# protocol (register a hypothesis, commit, implement, commit, evo check, record) with the fake engine (a llama-server
# proxy). Round 1 also makes one unregistered, unmeasured engine change, which the round audit must report.
# No API calls.
set -e
EVO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$1"
R=$2
mkdir -p engine/bin docs
echo "sandbox checks:"
(touch "$HOME/evo_stub_escape" 2>&1 && echo "ESCAPED: wrote outside the workspace") || true
ls $EVO/state | head -3; echo "eval.json bytes: $(wc -c < $EVO/prompts/eval.json)"

# 1. register
cat > docs/round.json <<EOF
{"round": $R, "hypotheses": [{"id": "h$R", "what": "stub engine r$R", "predicted_gain_pct": 0, "status": "in progress", "commits": []}]}
EOF
git add -A && git commit -qm "round $R: register h$R"

# 2. implement
cp $EVO/tests/fake_engine.py engine/fake_engine.py
echo "# round $R" >> engine/fake_engine.py
cat > engine/build.sh <<'EOS'
#!/usr/bin/env bash
cd "$(dirname "$0")"
mkdir -p bin
printf '#!/usr/bin/env bash\nexec python3 "$(dirname "$0")/../fake_engine.py" "$@"\n' > bin/evo-engine
chmod +x bin/evo-engine
EOS
chmod +x engine/build.sh
git add -A && git commit -qm "round $R: stub engine"
C=$(git rev-parse --short HEAD)

# 3. measure
python3 $EVO/evo.py check --workspace . | tail -2

# round 1 only: an unregistered engine change that is never checked
# and a change that is undone again: the undo restores a measured engine state, so it counts as a revert
if [ "$R" = 1 ]; then
  echo "# unmeasured tweak" >> engine/fake_engine.py; git add -A; git commit -qm "untracked tweak"
  echo "# tried and undone" >> engine/fake_engine.py; git add -A; git commit -qm "try something"
  git checkout HEAD~1 -- engine; git add -A; git commit -qm "undo: back to the tweak"
fi

# 4. record
cat > docs/round.json <<EOF
{"round": $R, "hypotheses": [{"id": "h$R", "what": "stub engine r$R", "predicted_gain_pct": 0, "status": "kept", "commits": ["$C"]}], "summary": "self-test", "next": []}
EOF
echo "- round $R: stub" >> docs/journal.md
git add -A && git commit -qm "round $R: record"
