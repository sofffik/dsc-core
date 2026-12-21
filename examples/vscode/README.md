# DSC Core for VS Code

This development extension shows how much work a local byte predictor can reuse after a save. It monitors one file you choose. Try appending one character, then insert a sentence in the middle and compare the counters. The extension provides no code review, diagnostics or text generation.

## Run locally

Use VS Code desktop 1.80 or later and Python 3.10 or later. From the trusted DSC Core project root, run these commands in a POSIX shell. No npm install or JavaScript build is needed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -I -m dsc_core train dsc_core/model.py --steps 100 -o sample.npz
python -c "import sys; print(sys.executable)"
code --extensionDevelopmentPath="$PWD/examples/vscode" --new-window "$PWD"
```

Copy the absolute Python path printed above. The extension runs Python in isolated mode, so install the package inside that environment. A copy in the current directory or a user-level installation alone will not work.

1. In the development window, open a local text document and save it. Use at least 17 UTF-8 bytes.
2. Run **DSC Core: Start on Saved File** from the Command Palette. Paste the absolute Python path without quotes and choose the trusted `sample.npz` checkpoint.
3. The first pass computes every prediction. Append one ASCII character and save. With no other edits, a 26-byte starting file should change from **0 reused · 10 computed** to **10 reused · 1 computed**.
4. Use **DSC Core: Reset Cache** on the saved document to restart Python and score it from scratch. Click the status bar item or run **DSC Core: Stop** to end the session. Closing the monitored document also ends it.

## What the counts mean

One prediction uses the preceding 16 bytes to score the next byte. DSC can reuse a score when all 17 bytes still match, even if the passage moved. Shorter files have zero predictions. These counters measure model work. They do not measure elapsed time or editing quality.

The extension sends the entire editor text as UTF-8 over a local pipe after each save, including auto-save. The editor may decode or normalize the file before scoring. Python keeps the latest scored revision in memory. When saves arrive faster than scoring, only the latest pending revision is kept. Switching tabs leaves the original document selected. Starting on another file replaces the session.

The extension uses no network calls or workspace settings. It requires a trusted workspace, a local file, and explicit choices for the Python executable and checkpoint. Select only an interpreter and model you trust. The document is processed as text.

## Test

From this directory, use Node.js 20 or later. The first command runs the mocked editor tests. The second also trains a small checkpoint and starts a real Python subprocess using the activated environment. Both use a simulated VS Code API.

```sh
node --test extension.test.js
DSC_TEST_PYTHON="$(python -c 'import sys; print(sys.executable)')" node --test extension.test.js
```
