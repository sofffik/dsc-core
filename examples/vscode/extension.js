'use strict';

const path = require('node:path');
const readline = require('node:readline');

function local(filename) {
    return path.isAbsolute(filename) && !filename.includes('\0') && !/^[\\/]{2}/.test(filename);
}

function eligible(doc) {
    return doc && !doc.isClosed && !doc.isDirty && !doc.isUntitled &&
        doc.uri.scheme === 'file' && !doc.uri.authority && local(doc.uri.fsPath);
}

function activate(context, api = require('vscode'), spawn = require('node:child_process').spawn) {
    const { commands, window, workspace } = api;
    const status = window.createStatusBarItem(api.StatusBarAlignment.Left);
    status.command = 'dscCore.stop';
    let active;
    let generation = 0;

    function stop() {
        generation++;
        const session = active;
        active = undefined;
        status.hide();
        if (session) {
            session.lines.close();
            session.child.stdin.end();
            session.child.kill();
        }
    }

    function fail(session, message) {
        if (session !== active) return;
        stop();
        window.showErrorMessage(message);
    }

    function send(session, text) {
        // One request in flight and at most one pending revision.
        if (session.busy) {
            session.pending = text;
            return;
        }
        session.busy = true;
        status.text = 'DSC scoring…';
        session.child.stdin.write(JSON.stringify({ text }) + '\n');
    }

    function start(doc, python, model) {
        stop();
        if (!workspace.isTrusted || !eligible(doc)) {
            window.showErrorMessage('Select a saved local file in a trusted workspace.');
            return;
        }
        // Never resolve executable names, Python modules or settings from a project.
        let child;
        try {
            child = spawn(python, ['-I', '-m', 'dsc_core', 'stream', '--model', model], {
                cwd: path.dirname(python), shell: false, windowsHide: true, stdio: ['pipe', 'pipe', 'ignore']
            });
        } catch {
            window.showErrorMessage('Could not start the selected Python interpreter.');
            return;
        }
        const lines = readline.createInterface({ input: child.stdout, crlfDelay: Infinity });
        const session = { doc, child, lines, python, model };
        active = session;
        const exited = () => fail(session, 'DSC stopped. Check the installed interpreter and checkpoint.');
        child.on('error', exited);
        child.on('close', exited);
        child.stdin.on('error', exited);
        lines.on('error', exited);
        lines.on('line', line => {
            if (active !== session) return;
            let result;
            try { result = JSON.parse(line); } catch { return fail(session, 'Invalid DSC response.'); }
            if (result?.error) return fail(session, 'DSC could not score this revision.');
            if (!session.busy || ![result?.reused, result?.computed].every(n => Number.isSafeInteger(n) && n >= 0)) {
                return fail(session, 'Invalid DSC counts.');
            }
            status.text = `DSC  ${result.reused} reused · ${result.computed} computed`;
            session.busy = false;
            if (session.pending !== undefined) {
                const next = session.pending;
                session.pending = undefined;
                send(session, next);
            }
        });
        status.tooltip = `DSC Core · ${path.basename(doc.uri.fsPath)} · Click to stop`;
        status.show();
        send(session, doc.getText());
    }

    async function select() {
        const doc = window.activeTextEditor?.document;
        if (!workspace.isTrusted || !eligible(doc)) {
            return window.showErrorMessage('Select a saved local file in a trusted workspace.');
        }
        const choice = ++generation;
        const python = await window.showInputBox({
            prompt: 'Absolute path to a trusted Python executable with dsc-core installed',
            validateInput: value => local(value) ? undefined : 'Enter an absolute local path.'
        });
        if (!python || !local(python) || choice !== generation) return;
        const files = await window.showOpenDialog({
            title: 'Choose a trusted DSC checkpoint', filters: { 'DSC model': ['npz'] },
            canSelectMany: false, canSelectFolders: false, canSelectFiles: true
        });
        const model = files?.[0];
        if (!model || choice !== generation) return;
        if (model.scheme !== 'file' || model.authority || !local(model.fsPath)) {
            return window.showErrorMessage('Select a local DSC checkpoint.');
        }
        start(doc, python, model.fsPath);
    }

    context.subscriptions.push(
        { dispose: stop },
        status,
        commands.registerCommand('dscCore.start', select),
        commands.registerCommand('dscCore.stop', stop),
        commands.registerCommand('dscCore.reset', () => {
            if (active) start(active.doc, active.python, active.model);
        }),
        workspace.onDidSaveTextDocument(doc => {
            if (active?.doc === doc) {
                if (workspace.isTrusted && eligible(doc)) send(active, doc.getText());
                else stop();
            }
        }),
        workspace.onDidCloseTextDocument(doc => { if (active?.doc === doc) stop(); })
    );
}

module.exports = { activate };
