'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter, once } = require('node:events');
const { PassThrough } = require('node:stream');
const { execFileSync, spawn } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { activate } = require('./extension');

function fixture({ interpreter = path.resolve('my python'), checkpoint = path.resolve('model file.npz'),
                   launcher } = {}) {
    const doc = { uri: { scheme: 'file', fsPath: path.resolve('notes.txt') },
                  text: '0123456789abcdefghijklmnop', getText() { return this.text; } };
    const status = { show() { this.visible = true; }, hide() { this.visible = false; }, dispose() {} };
    const events = {}, commands = {}, children = [], errors = [];
    const register = (target, key, callback) => {
        target[key] = callback;
        return { dispose() { delete target[key]; } };
    };
    const api = {
        window: {
            activeTextEditor: { document: doc },
            showInputBox: async () => interpreter,
            showOpenDialog: async () => [{ scheme: 'file', fsPath: checkpoint }],
            showErrorMessage: message => errors.push(message),
            createStatusBarItem: () => status
        },
        commands: { registerCommand: (id, fn) => register(commands, id, fn) },
        workspace: {
            isTrusted: true,
            onDidSaveTextDocument: fn => register(events, 'save', fn),
            onDidCloseTextDocument: fn => register(events, 'close', fn)
        },
        StatusBarAlignment: { Left: 1 }
    };
    function launch(file, args, options) {
        assert.equal(file, interpreter);
        assert.deepEqual(args, ['-I', '-m', 'dsc_core', 'stream', '--model', checkpoint]);
        assert.equal(options.shell, false);
        assert.equal(options.cwd, path.dirname(interpreter));
        const child = launcher ? launcher(file, args, options) : Object.assign(new EventEmitter(), {
            stdin: new PassThrough(), stdout: new PassThrough(), kill() { this.killed = true; }
        });
        children.push(child);
        return child;
    }
    const context = { subscriptions: [] };
    activate(context, api, launch);
    return { api, doc, status, events, children, errors, run: name => commands['dscCore.' + name](),
             dispose: () => context.subscriptions.forEach(item => item.dispose()) };
}

test('watches one document, coalesces saves, stops and resets', async () => {
    const f = fixture();
    await f.run('start');
    const child = f.children[0];
    assert.deepEqual(JSON.parse(child.stdin.read()), { text: f.doc.text });
    f.events.save({ ...f.doc });
    f.events.close({ ...f.doc });
    assert.equal(child.stdin.read(), null);
    f.doc.text = 'intermediate';
    f.events.save(f.doc);
    f.doc.text = 'line one\n"λ"\n';
    f.events.save(f.doc);
    assert.equal(child.stdin.read(), null);
    child.stdout.write('{"reused":0,"computed":10,"mean_loss":0.5}\n');
    assert.deepEqual(JSON.parse(child.stdin.read()), { text: f.doc.text });
    child.stdout.write('{"reused":3,"computed":7,"mean_loss":1}\n');
    assert.match(f.status.text, /3 reused · 7 computed/);
    f.run('reset');
    assert.ok(child.killed);
    child.emit('close');
    assert.equal(f.errors.length, 0);
    assert.deepEqual(JSON.parse(f.children[1].stdin.read()), { text: f.doc.text });
    f.events.close(f.doc);
    assert.ok(f.children[1].killed);
    assert.equal(f.status.visible, false);
    await f.run('start');
    f.run('stop');
    assert.ok(f.children[2].killed);
    await f.run('start');
    f.dispose();
    assert.ok(f.children[3].killed);
});

test('ignores workspace configuration and refuses unsafe inputs', async () => {
    for (const f of [fixture({ interpreter: 'python' }), fixture({ checkpoint: 'file.npz' })]) {
        await f.run('start');
        assert.equal(f.children.length, 0);
    }
    const f = fixture();
    f.api.workspace.isTrusted = false;
    await f.run('start');
    f.api.workspace.isTrusted = true;
    f.doc.isDirty = true;
    await f.run('start');
    f.doc.isDirty = false;
    f.doc.uri.scheme = 'vscode-remote';
    await f.run('start');
    assert.equal(f.children.length, 0);
    f.dispose();
});

test('stops cleanly on process or protocol failure', async () => {
    const failed = fixture({ launcher() { throw new Error('launch refused'); } });
    await failed.run('start');
    assert.equal(failed.errors.length, 1);
    failed.dispose();
    const f = fixture();
    await f.run('start');
    f.children[0].stdout.write('{"error":"failed"}\n');
    assert.ok(f.children[0].killed);
    await f.run('start');
    f.children[1].emit('error', new Error('spawn failed'));
    assert.equal(f.status.visible, false);
    assert.equal(f.errors.length, 2);
    f.dispose();
});

const python = process.env.DSC_TEST_PYTHON;
test('installed DSC Core scores a saved edit over real pipes', { skip: !python, timeout: 20000 }, async t => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'dsc-test-'));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const checkpoint = path.join(dir, 'sample model.npz');
    execFileSync(python, ['-I', '-m', 'dsc_core', 'train', __filename, '--steps', '2', '-o', checkpoint]);
    const f = fixture({ interpreter: python, checkpoint, launcher: spawn });
    t.after(f.dispose);
    await f.run('start');
    const child = f.children[0];
    await once(child.stdout, 'data');
    assert.match(f.status.text, /0 reused · 10 computed/);
    f.doc.text += '!';
    f.events.save(f.doc);
    await once(child.stdout, 'data');
    assert.match(f.status.text, /10 reused · 1 computed/);
    f.run('stop');
    await once(child, 'close');
});
