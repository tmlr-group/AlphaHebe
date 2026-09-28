"""Parse candidate source without executing it; runtime loading is a separate check."""

NATIVE_SYNTAX_CHECK = r"""// Parse stripped JS; Node --check file.ts can skip validation.
import { readFileSync } from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import { extname } from 'node:path';
import { SourceTextModule } from 'node:vm';
const path = process.argv[2];
if (!path) throw new Error('Usage: node check_pi_syntax.mjs CANDIDATE');
const source = readFileSync(path, 'utf8');
const javascript = ['.ts', '.mts', '.cts'].includes(extname(path).toLowerCase())
  ? stripTypeScriptTypes(source, { mode: 'strip' }) : source;
// Construction parses ESM without linking, evaluating candidate code, or spawning.
new SourceTextModule(javascript, { identifier: path });
console.log('Syntax check passed: ' + path);
"""
