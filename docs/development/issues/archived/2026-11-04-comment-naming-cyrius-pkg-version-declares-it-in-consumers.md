# A comment naming `CYRIUS_PKG_VERSION` declares the constant in every consumer of the bundle

**Filed:** 2026-11-04 (found by hoosh 2.9.11, tracing a benchmark shift)
**Severity:** Low. No wrong value. But every program that includes `dist/ai-hwaccel.cyr` gets an unused global,
and its version string becomes the first literal in `.rodata`. That literal's length then shifts every later
literal, which moved hoosh benchmark rows by up to 25% between releases.
**Owner: AI-HWACCEL** for the trigger (a one-line comment rewording). The root cause is upstream in cyrius:
`cyrius/docs/development/issues/2026-11-04-pkgver-declared-by-a-comment-mention.md`.
**Repos:** ai-hwaccel `2.5.6` · cyrius `6.7.18` · hoosh `2.9.11`
**Status:** FIXED, twice. Archived with ai-hwaccel 2.5.7.

> - **Upstream, in cyrius 6.7.20:** the constant is declared when code names it,
>   not when a comment does.
> - **Here, in 2.5.7:** the comment is reworded as proposed below, so a consumer
>   still on an older cyrius is cured by the bundle alone.
>   `grep -c CYRIUS_PKG_ dist/ai-hwaccel.cyr` prints 0.

## Summary

`src/detect/command.cyr:222` carries this comment, and so does `dist/ai-hwaccel.cyr` (line 2520 at 2.5.6):

```
# root (e.g. a pip-installed wheel) those are not cwd-relative. --version is
# compiled in (CYRIUS_PKG_VERSION) since 2.5.5 and reads no file.
```

cycc declares `var CYRIUS_PKG_VERSION = "<version>";` only when the expanded compile unit contains the bytes
`CYRIUS_PKG_`. Its check (`PP_RESOLVE_PKGVER`) matches comments too. A consumer that vendors the dist bundle (hoosh
lists it in `[deps]`, so cbt prepends it to every compile) gets the declaration with the CONSUMER's version, though
the consumer never reads it.

The declaration's string is emitted first, so it heads `.rodata`. cycc packs literals unaligned, so a version that
grows by a byte moves every later literal by a byte, across 8-byte boundaries. stdlib `strlen` costs up to 1.8×
more on a misaligned string. In hoosh:
- `cache_get_hit` went from 119 to 146 ns between 2.9.9 and 2.9.10, on unchanged code;
- hoosh's bench built without ai-hwaccel has no version literal, and its 2.9.9 and 2.9.10 builds are
  byte-identical.

## Reproduction

In hoosh at 2.9.11, or any consumer listing ai-hwaccel 2.5.6 in `[deps]`:

```sh
cyrius build tests/hoosh.bcyr /tmp/b && grep -c -a "$(cat VERSION)" /tmp/b    # 1: the literal is there
```

It is the first bytes of `.rodata` (`readelf -S /tmp/b`, then `xxd` at the `.rodata` offset).

## Proposed fix

Reword the comment so it no longer contains the bytes `CYRIUS_PKG_`, e.g.:

```
# compiled in (cyrius's package-version constant) since 2.5.5 and reads no file.
```

The CLI's real use, `src/cli.cyr:221` (`return CYRIUS_PKG_VERSION;`), is not in the dist bundle, so the CLI build
keeps the declaration and only consumers of the bundle stop getting it.
After the change, `grep -c CYRIUS_PKG_ dist/ai-hwaccel.cyr` should print 0. A consumer cannot reword it locally,
because `cyrius deps` re-vendors the file and `deps --verify` checks its hash.

## Consumer-side workaround

hoosh 2.9.11 makes its benchmarks independent of literal placement (it times 8-aligned heap copies of its string
inputs). The declaration itself stays in every hoosh binary until this comment changes or cyrius stops matching
comments.
