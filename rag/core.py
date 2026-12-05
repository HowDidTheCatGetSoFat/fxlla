#!/usr/bin/env python3
"""fxlla RAG: index files into a local knowledge base and search them.

Storage is a SQLite database under <store>/kb. Embeddings come from a local
llama.cpp embedding server running the catalog model selected by
FXLLA_EMBED_MODEL (default: the 'embed' alias). Standard library only,
plus llama-server for embeddings.

Search defaults to a brute-force cosine scan. Set FXLLA_KB_INDEX=1 and run this
module under a python that can load extensions (e.g. `uv run --with sqlite-vec`)
to use a sqlite-vec KNN index instead; the index is rebuilt from the chunks table
on demand and the code silently falls back to the scan when unavailable.

Usage (normally driven via `fxlla kb`):
  core.py add <kb> <path...>    index files or directories into a knowledge base
  core.py search <kb> <query>   top-k chunks for a query
  core.py ls                    list knowledge bases
  core.py rm <kb>               delete a knowledge base
  core.py reindex <kb>          re-embed every chunk with the current embedding model
  core.py eval                  score retrieval quality on the repo's own docs
"""
import argparse
import contextlib
import fcntl
import fnmatch
import glob
import hashlib
import json
import math
import os
import re
import sqlite3
import http.client
import struct
import subprocess
import sys
import time
import urllib.request

sys.path.append(os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
try:
    import fxlla_events
except Exception:  # telemetry is optional: never block the tool on it
    fxlla_events = None

STORE = os.environ.get("FXLLA_STORE", "")
KB_DIR = os.path.join(STORE, "kb")
DB_PATH = os.path.join(KB_DIR, "kb.db")
EMBED_PORT = int(os.environ.get("FXLLA_EMBED_PORT", "8090"))

# Which catalog alias supplies the embeddings. `fxlla pull <alias>` names the
# directory after the alias, so choosing a model is naming one. Unset means the
# original `embed` alias, which is what every base built so far was indexed with.
_EMBED_ENV = os.environ.get("FXLLA_EMBED_MODEL", "").strip()
EMBED_ALIAS = _EMBED_ENV or "embed"


def _index_enabled():
    return os.environ.get("FXLLA_KB_INDEX", "").lower() in ("1", "true", "yes", "on")


def _embed_dir():
    # The alias becomes a path component, so it may not walk out of the store.
    if EMBED_ALIAS in (".", "..") or not re.match(r"^[A-Za-z0-9._-]+$", EMBED_ALIAS):
        sys.exit("invalid FXLLA_EMBED_MODEL '%s' (use letters, digits, . _ -)"
                 % EMBED_ALIAS)
    return os.path.join(STORE, "models", EMBED_ALIAS)


def _embed_model():
    """Weights of the selected model, or None when none are installed.

    `fxlla pull` records the file it fetched in `.entry`. Trusting that keeps the
    choice deterministic when a directory ends up holding two quants of the same
    model, where globbing would silently take whichever sorts first.
    """
    directory = _embed_dir()
    try:
        with open(os.path.join(directory, ".entry"), encoding="utf-8") as fh:
            entry = os.path.basename(fh.read().strip())
        if entry:
            path = os.path.join(directory, entry)
            if os.path.isfile(path):
                return path
    except OSError:
        pass
    ggufs = sorted(glob.glob(os.path.join(directory, "*.gguf")))
    return ggufs[0] if ggufs else None


# The poll interval is what decides the cost of a query: the server answers in
# well under a second, so at a one-second interval every search slept through a
# server that was already up. The deadline is generous instead, because a larger
# model on an external disk can genuinely take a while to load.
_READY_TIMEOUT = 180.0
_POLL_INTERVAL = 0.02
# A loaded machine can be slow to answer /health. Too short a timeout reports a
# working server as absent, which then fails the query outright.
_HEALTH_TIMEOUT = 5.0


def _server_healthy(timeout=_HEALTH_TIMEOUT):
    try:
        urllib.request.urlopen(
            f"http://127.0.0.1:{EMBED_PORT}/health", timeout=timeout).read()
        return True
    except Exception:
        return False


def _server_model(timeout=_HEALTH_TIMEOUT):
    """Weights the running server reports holding, or None when it will not say.

    llama.cpp answers /props with the path it loaded. Another embedding server,
    or an older build, leaves us unable to tell - which is not the same as a
    mismatch, so the caller treats the two differently.
    """
    try:
        props = json.load(urllib.request.urlopen(
            f"http://127.0.0.1:{EMBED_PORT}/props", timeout=timeout))
    except Exception:
        return None
    if not isinstance(props, dict):
        return None
    # model_path only. model_alias looks like a usable fallback and is a trap:
    # llama-server's --alias replaces it with a name of the operator's choosing,
    # which no path can ever equal, so the one case it would cover - a server
    # fxlla did not start - is the case most likely to be aliased. Treating a
    # missing model_path as unverifiable keeps that server working.
    return props.get("model_path") or None


# A server outlives the command that started it, so switching models leaves the
# previous one listening. Reuse used to adopt whatever answered: with no model
# installed at all, add and search both succeeded against a borrowed server. That
# was harmless while one model was possible and is not any more - nomic and
# embeddinggemma are both 768-dim, qwen3-embedding and bge-large both 1024, so
# _require_dim cannot see the difference and the store is silently poisoned.
def _require_server_model(wanted):
    running = _server_model()
    if running is not None and wanted is not None:
        if os.path.realpath(running) != os.path.realpath(wanted):
            sys.exit(
                "the embedding server on port %d holds %s, but this command is "
                "configured for %s. Vectors from two models are not comparable "
                "and, at equal width, nothing downstream can detect the mix. "
                "Stop it with 'fxlla kb stop', or point FXLLA_EMBED_PORT at the "
                "right server." % (EMBED_PORT, running, wanted))
        return
    # Unverifiable. Pointing FXLLA_EMBED_PORT at a server fxlla did not start is
    # a legitimate setup, so this proceeds - but only says so out loud once the
    # user is actually choosing between models, where being wrong costs a store.
    if _EMBED_ENV and running is None:
        print("warning: the embedding server on port %d does not report which "
              "model it loaded, so '%s' could not be confirmed."
              % (EMBED_PORT, EMBED_ALIAS), file=sys.stderr)


# Runs a local llama.cpp embedding server for the lifetime of the context, or
# reuses one that is already listening.
# Query-side instruction per model family, matched on the weights' file name.
# Qwen3-Embedding is trained with an instruction on the query only and raw
# documents, so adding it needs no reindex; Qwen reports 1-5% better retrieval
# with it. nomic and embeddinggemma want a prefix on BOTH sides, so a
# query-only prefix would skew them; they stay unprefixed.
_QUERY_PREFIXES = (
    ("qwen3-embedding", "Instruct: Given a web search query, retrieve relevant "
                        "passages that answer the query\nQuery: "),
)


def query_prefix(model_path):
    name = os.path.basename(model_path or "").lower()
    for marker, prefix in _QUERY_PREFIXES:
        if marker in name:
            return prefix
    return ""


class Embedder:
    # True when this instance launched the embedding server (a cold start),
    # false when it reused one that was already listening.
    started = False
    # Weights of the selected model, set on enter; decides the query prefix.
    model_path = None

    def __enter__(self):
        # A server someone else started is not ours to stop. Reusing it is also
        # what makes repeated queries cost milliseconds: leave one running and
        # searches skip startup entirely.
        self.proc = None
        self._lock = None
        wanted = _embed_model()
        self.model_path = wanted
        # Naming a model that is not installed is a mistake worth reporting on its
        # own: otherwise a leftover server answers and the search quietly runs on
        # the previous model instead of the one that was asked for.
        if wanted is None and _EMBED_ENV:
            sys.exit("FXLLA_EMBED_MODEL selects '%s' but no weights are installed "
                     "at %s. Run: fxlla pull %s"
                     % (EMBED_ALIAS, _embed_dir(), EMBED_ALIAS))
        if _server_healthy():
            _require_server_model(wanted)
            return self
        # Serialize starting one. Without this, concurrent searches each spawn a
        # server, all but one fail to bind, and the losers have to guess whether
        # the port is held by a peer or by something unrelated. Holding the lock
        # makes that unambiguous: nobody else is starting one, so if ours dies the
        # failure is real.
        os.makedirs(KB_DIR, exist_ok=True)
        self._lock = open(os.path.join(KB_DIR, "embed.lock"), "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX)
            if _server_healthy():  # started while we waited for the lock
                _require_server_model(wanted)
                return self
            model = wanted if wanted is not None else _embed_model()
            if not model:
                sys.exit("embedding model not found. Run: fxlla pull embed --quant Q5_K_M")
            # No --pooling: every embedding GGUF declares its own pooling_type and
            # llama.cpp honours it. Forcing mean was right for nomic and wrong for
            # the rest - bge wants CLS, qwen3-embedding wants last-token - which
            # degrades them silently, since a badly pooled vector is still a
            # vector. Verified: omitting the flag reproduces --pooling mean
            # bit-for-bit on nomic, while --pooling cls visibly differs.
            # An embedding input must fit in one physical batch, and the default
            # is 512 tokens: an 800-character chunk of hex-dense text (523
            # tokens, seen in a symbol table) failed with HTTP 500 and aborted
            # the whole `kb add`. With 8192 one input may be up to 8192 tokens;
            # chunks stay far below (1200 characters plus a short header).
            self.proc = subprocess.Popen(
                ["llama-server", "--embeddings", "-m", model, "--host", "127.0.0.1",
                 "--port", str(EMBED_PORT), "-c", "8192", "-b", "8192",
                 "-ub", "8192"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.started = True
            deadline = time.time() + _READY_TIMEOUT
            while time.time() < deadline:
                if _server_healthy():
                    return self
                if self.proc.poll() is not None:
                    self.proc = None
                    sys.exit("the embedding server exited on start. Port %d may be "
                             "held by something else, or the model may be unreadable."
                             % EMBED_PORT)
                time.sleep(_POLL_INTERVAL)
            self.__exit__(None, None, None)
            sys.exit("embedding server did not become ready")
        finally:
            self._release_lock()

    def _release_lock(self):
        if self._lock is not None:
            try:
                fcntl.flock(self._lock, fcntl.LOCK_UN)
                self._lock.close()
            except Exception:
                pass
            self._lock = None

    def _post(self, texts):
        body = json.dumps({"input": texts}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{EMBED_PORT}/v1/embeddings", data=body,
            headers={"Content-Type": "application/json"})
        data = json.load(urllib.request.urlopen(req, timeout=300))
        return [d["embedding"] for d in data["data"]]

    def embed(self, texts):
        try:
            return self._post(texts)
        # HTTPError subclasses OSError, so it has to be caught first or the retry
        # below swallows it - and retrying a rejected request is pointless anyway.
        except urllib.error.HTTPError as exc:
            sys.exit("the server on port %d rejected an embedding request (%s). Is "
                     "it an embedding server, started with --embeddings?"
                     % (EMBED_PORT, exc))
        except (http.client.RemoteDisconnected, ConnectionError, OSError) as first:
            # A borrowed server can be stopped by its owner while our request is
            # in flight. Re-acquire - starting one if needed - and try once more,
            # rather than dying with a traceback halfway through an index.
            self.__enter__()
            try:
                return self._post(texts)
            except Exception:
                sys.exit("the embedding server on port %d stopped responding (%s)"
                         % (EMBED_PORT, first))

    def embed_query(self, query):
        """Embed one search query, with the model's query instruction."""
        return self.embed([query_prefix(self.model_path) + query])[0]

    def __exit__(self, *_a):
        self._release_lock()
        if self.proc is None:
            return  # someone else's server: leave it running
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def _db():
    os.makedirs(KB_DIR, exist_ok=True)
    # A search syncs (writes) too, so concurrent commands wait for the write
    # lock instead of failing at once with "database is locked".
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute(
        "CREATE TABLE IF NOT EXISTS chunks "
        "(kb TEXT, source TEXT, idx INTEGER, text TEXT, emb BLOB)"
    )
    con.execute("CREATE INDEX IF NOT EXISTS chunks_kb ON chunks(kb)")
    # What each source was indexed from, so `kb sync` re-reads only files whose
    # mtime or size changed, and the paths a base was built from, so it also
    # finds new files and drops deleted ones.
    con.execute(
        "CREATE TABLE IF NOT EXISTS sources (kb TEXT, source TEXT, path TEXT, "
        "mtime_ns INTEGER, size INTEGER, PRIMARY KEY (kb, source))")
    create = ("CREATE TABLE IF NOT EXISTS roots (kb TEXT, path TEXT, given TEXT, "
              "cwd TEXT, exclude TEXT, PRIMARY KEY (kb, path))")
    cols = [r[1] for r in con.execute("PRAGMA table_info(roots)")]
    if cols and "given" not in cols:
        # First layout (one day, unreleased): keyed by the path as typed, so
        # the same relative path from two directories collided. Migrated in
        # one transaction, re-checked under the lock, so a kill or a second
        # process mid-way cannot lose the recorded paths.
        con.commit()
        con.execute("BEGIN IMMEDIATE")
        try:
            cols = [r[1] for r in con.execute("PRAGMA table_info(roots)")]
            if "given" not in cols:
                rows = con.execute("SELECT kb, path, cwd, exclude FROM roots").fetchall()
                con.execute("DROP TABLE roots")
                con.execute(create)
                for kb, given, cwd, exclude in rows:
                    full = given if os.path.isabs(given) else os.path.join(cwd, given)
                    con.execute("INSERT OR REPLACE INTO roots VALUES (?,?,?,?,?)",
                                (kb, os.path.realpath(full), given, cwd, exclude))
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
    con.execute(create)
    con.commit()
    return con


# Vector width already stored for a knowledge base, or None when it is empty.
def _kb_dim(con, kb):
    row = con.execute(
        "SELECT length(emb) FROM chunks WHERE kb=? LIMIT 1", (kb,)).fetchone()
    return row[0] // 4 if row else None


# Embeddings from a different model are not comparable with the stored ones, and
# _cosine silently zips to the shorter vector, so a mismatch does not fail - it
# quietly returns nonsense and, on add, mixes widths into one base permanently.
# The reachable cause is a server on EMBED_PORT belonging to another model.
def _require_dim(con, kb, vector):
    stored = _kb_dim(con, kb)
    if stored is not None and len(vector) != stored:
        sys.exit(
            "the embedding server returned %d dimensions but '%s' holds %d. That "
            "server is a different model than the one this base was built with. "
            "Either point FXLLA_EMBED_MODEL back at the model it was built with, "
            "or re-embed it with the current one: fxlla kb reindex %s"
            % (len(vector), kb, stored, kb))


def _valid_kb(name):
    if not re.match(r"^[A-Za-z0-9._-]+$", name or ""):
        sys.exit("invalid knowledge base name (use letters, digits, . _ -)")
    return name


def chunk_text(text, size=800, overlap=120):
    text = text.strip()
    out = []
    i = 0
    while i < len(text):
        piece = text[i:i + size]
        if piece.strip():
            out.append(piece)
        i += max(size - overlap, 1)
    return out


# Chunk body size for chunk_document, in characters (the header is extra).
# Chosen on two tests (2026-12-05): 1200 beat 800 and 1600 on a 10-query
# test over 250 notes (9 vs 8 and 7 of 10 in the top 3) and matched 800 on
# the repo eval (MRR 0.921, up from 0.866 with plain 800-character windows).
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 120
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_MARKDOWN_EXTS = (".md", ".markdown", ".rst")


def _sections(text):
    """Split markdown into (heading trail, body) pairs. Headings inside fenced
    code blocks are not headings."""
    trail, body, out, fence = [], [], [], None
    for line in text.splitlines():
        # A fence opens on ``` or ~~~ indented at most 3 spaces and closes only
        # on the same character, at least as long (CommonMark), so a ``` line
        # inside a ~~~ block does not end it.
        f = _FENCE.match(line)
        if f and fence is None:
            fence = f.group(1)
        elif f and f.group(1)[0] == fence[0] and len(f.group(1)) >= len(fence) \
                and not line.strip()[len(f.group(1)):].strip():
            fence = None
        m = None if fence is not None else _HEADING.match(line)
        if m:
            out.append((list(trail), "\n".join(body)))
            level = len(m.group(1))
            trail = [t for t in trail if t[0] < level] + [(level, m.group(2).strip())]
            body = []
        else:
            body.append(line)
    out.append((list(trail), "\n".join(body)))
    return [([t for _l, t in tr], b) for tr, b in out]


def _pack_lines(para, size, overlap):
    """A paragraph too long for one chunk is usually a list or a table: pack it
    line by line so each entry stays whole, and repeat a table's header rows
    in every chunk so a row keeps its column names. Only a single line longer
    than size is cut into fixed windows."""
    lines = para.split("\n")
    head = ""
    if (len(lines) > 2 and lines[0].lstrip().startswith("|")
            and re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[1])):
        head, lines = lines[0] + "\n" + lines[1], lines[2:]
    room = max(size - len(head) - 1, size // 2) if head else size
    out, cur = [], ""
    for line in lines:
        if not line.strip():
            continue
        if len(line) > room:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(chunk_text(line, room, overlap))
        elif cur and len(cur) + 1 + len(line) > room:
            out.append(cur)
            cur = line
        else:
            cur = cur + "\n" + line if cur else line
    if cur:
        out.append(cur)
    return [head + "\n" + c for c in out] if head else out


def _pack_paragraphs(body, size, overlap):
    """Greedy-pack blank-line paragraphs up to size; a paragraph longer than
    size falls back to fixed windows."""
    out, cur = [], ""
    for para in re.split(r"\n[ \t]*\n", body):
        para = para.strip()
        if not para:
            continue
        if len(para) > size:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(_pack_lines(para, size, overlap))
        elif cur and len(cur) + 2 + len(para) > size:
            out.append(cur)
            cur = para
        else:
            cur = cur + "\n\n" + para if cur else para
    if cur:
        out.append(cur)
    return out


def chunk_document(text, source=""):
    """Chunks that each say where they come from.

    A fixed window cut an answer in two: one half named the topic, the other
    held the fact, and neither matched a query about both. Markdown is now cut
    at headings and packed by paragraph, and every chunk starts with the file
    name and its heading trail, so the half that holds the fact still names
    the topic. Other files keep fixed windows, prefixed with the file name.
    """
    name = os.path.basename(source)
    is_md = name.lower().endswith(_MARKDOWN_EXTS)
    out = []
    if is_md:
        for trail, body in _sections(text):
            header = " > ".join([name] + trail)[:200]
            for piece in _pack_paragraphs(body, CHUNK_SIZE, CHUNK_OVERLAP):
                out.append(header + "\n" + piece)
    else:
        for piece in chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP):
            out.append((name + "\n" + piece) if name else piece)
    return out


# Telemetry: one record per kb command in <state dir>/kb.jsonl, written after the
# command finishes. Only counts, timings and the base name are recorded, never
# query text, chunk text or paths. Commands fill in what they know with _note().
_EVENT = {}


def _note(**fields):
    _EVENT.update(fields)


def _error_line(code):
    text = str(code).strip().splitlines()
    first = text[0] if text else ""
    home = os.path.expanduser("~")
    if home and home != "/":
        first = first.replace(home, "~")
    return first[:200]


@contextlib.contextmanager
def _recorded(kind, defaults):
    """Time a command and append its kb event. Never changes what it does."""
    _EVENT.clear()
    _EVENT.update(defaults)
    begin = time.monotonic()
    error = None
    try:
        yield
    except SystemExit as e:
        if e.code not in (None, 0):
            error = _error_line(e.code) or "exit %s" % (e.code,)
        raise
    except BaseException as e:
        error = _error_line("%s: %s" % (type(e).__name__, e)) or type(e).__name__
        raise
    finally:
        try:
            if fxlla_events is not None:
                rec = {"kind": kind}
                rec.update(_EVENT)
                rec["duration_ms"] = int((time.monotonic() - begin) * 1000)
                rec["ok"] = error is None
                rec["error"] = error
                fxlla_events.append("kb", rec)
        except Exception:
            pass


def cmd_ls(_args):
    con = _db()
    rows = con.execute(
        "SELECT kb, COUNT(DISTINCT source), COUNT(*) FROM chunks GROUP BY kb"
    ).fetchall()
    if not rows:
        print("(no knowledge bases)")
        return
    for kb, sources, chunks in rows:
        print(f"{kb}\t{sources} sources\t{chunks} chunks")


def cmd_rm(args):
    _valid_kb(args.name)
    con = _db()
    n = con.execute("DELETE FROM chunks WHERE kb=?", (args.name,)).rowcount
    con.execute("DELETE FROM sources WHERE kb=?", (args.name,))
    con.execute("DELETE FROM roots WHERE kb=?", (args.name,))
    # Dropping a vec0 virtual table needs the extension loaded on this connection.
    # Load it best-effort; if it is unavailable the stale index is left behind and
    # a later search rebuilds it once the extension is present.
    _load_vec_raw(con)
    try:
        con.execute("DROP TABLE IF EXISTS %s" % _vec_table(args.name))
    except sqlite3.OperationalError:
        pass
    con.commit()
    print(f"removed {n} chunks from '{args.name}'")


TEXT_EXTS = {
    ".txt", ".md", ".rst", ".py", ".js", ".ts", ".swift", ".sh", ".json",
    ".yaml", ".yml", ".toml", ".html", ".css", ".go", ".rs", ".java",
    ".c", ".h", ".cpp", ".hpp",
}


def _pack(vec):
    return struct.pack(f"{len(vec)}f", *vec)


def _gather(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _dirs, names in os.walk(p):
                if (os.sep + ".git" + os.sep) in (root + os.sep) or root.endswith(os.sep + ".git"):
                    continue
                for n in names:
                    if os.path.splitext(n)[1].lower() in TEXT_EXTS:
                        files.append(os.path.join(root, n))
        elif os.path.isfile(p):
            files.append(p)
    return files


def _excluded(path, patterns):
    """True when path matches a --exclude glob, on the path as walked or its
    basename ('notes/data/*.json' or '*.json')."""
    norm = path[2:] if path.startswith("./") else path
    return any(fnmatch.fnmatchcase(norm, pat) or
               fnmatch.fnmatchcase(os.path.basename(norm), pat)
               for pat in patterns)


def _stat_key(path):
    st = os.stat(path)
    return st.st_mtime_ns, st.st_size


def _index_file(con, emb, kb, source, path):
    """(Re)index one file under the key `source`. Returns its chunk count, or
    None when the file could not be read."""
    try:
        # stat before reading: a save in between then leaves an older mtime
        # on record, and the next sync reads the file again.
        mtime_ns, size = _stat_key(path)
        with open(path, encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return None
    chunks = chunk_document(text, source)
    if chunks:
        # embed first: on failure the existing chunks are left intact
        vecs = emb.embed(chunks)
        _require_dim(con, kb, vecs[0])
    con.execute("DELETE FROM chunks WHERE kb=? AND source=?", (kb, source))
    if chunks:
        con.executemany(
            "INSERT INTO chunks VALUES (?,?,?,?,?)",
            [(kb, source, i, c, _pack(v)) for i, (c, v) in enumerate(zip(chunks, vecs))])
    con.execute("INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?)",
                (kb, source, os.path.realpath(path), mtime_ns, size))
    con.commit()
    return len(chunks)


def _forget(con, kb, source):
    con.execute("DELETE FROM chunks WHERE kb=? AND source=?", (kb, source))
    con.execute("DELETE FROM sources WHERE kb=? AND source=?", (kb, source))
    con.commit()


def _drop_vec(con, kb):
    # The vec0 index is judged stale by row count alone, so a file re-cut into
    # the same number of chunks would keep serving the old vectors. Any change
    # drops it; the next search rebuilds it from the chunks table.
    _load_vec_raw(con)
    try:
        con.execute("DROP TABLE IF EXISTS %s" % _vec_table(kb))
        con.commit()
    except sqlite3.OperationalError:
        pass


def _key(path, given, cwd):
    """The source key of a file found under a root: relative to the cwd of the
    `kb add` that recorded the root when the root was given relative, else
    absolute. Normalized, so './notes/a.md' and 'notes/a.md' are one key."""
    full = path if os.path.isabs(path) else os.path.join(cwd, path)
    if os.path.isabs(given):
        return os.path.normpath(full)
    return os.path.normpath(os.path.relpath(full, cwd))


def _walk_root(given, cwd, exclude):
    """(source key, path) for every file under one recorded root."""
    full = given if os.path.isabs(given) else os.path.join(cwd, given)
    out = []
    for f in _gather([full]):
        key = _key(f, given, cwd)
        if not _excluded(key, exclude):
            out.append((key, f))
    return out


def _resolve_keys(con, kb, pairs):
    """A key already taken by a different file (the same relative path added
    from two directories) falls back to the file's absolute path, so the two
    never overwrite each other."""
    owner = dict(con.execute("SELECT source, path FROM sources WHERE kb=?", (kb,)))
    out = []
    for key, path in pairs:
        real = os.path.realpath(path)
        have = owner.get(key)
        if have is not None and have != real:
            key = real
        owner[key] = real            # two new files in one batch too
        out.append((key, path))
    return out


def _update(con, emb, kb, pairs, force=False, log=print):
    """Index the (source, path) pairs that are new or whose mtime or size
    changed. Returns (files indexed, chunks, unchanged)."""
    known = {src: (m, z) for src, m, z in con.execute(
        "SELECT source, mtime_ns, size FROM sources WHERE kb=?", (kb,))}
    # Before keys were normalized, `kb add ./notes` stored './notes/a.md'.
    # Re-indexing under 'notes/a.md' must replace those chunks, not sit next
    # to them: they have no sources row, so nothing else would prune them.
    legacy = {}
    for (src,) in con.execute(
            "SELECT DISTINCT source FROM chunks WHERE kb=? AND source NOT IN "
            "(SELECT source FROM sources WHERE kb=?)", (kb, kb)):
        if os.path.normpath(src) != src:
            legacy.setdefault(os.path.normpath(src), []).append(src)
    files = total = same = 0
    for source, path in pairs:
        try:
            key = _stat_key(path)
        except OSError:
            continue
        if not force and known.get(source) == key:
            same += 1
            continue
        n = _index_file(con, emb, kb, source, path)
        if n is None:
            continue
        for old_key in legacy.pop(source, []):
            con.execute("DELETE FROM chunks WHERE kb=? AND source=?", (kb, old_key))
            con.commit()
        files += 1
        total += n
        _note(chunks_added=total)
        log(f"  {source}: {n} chunks")
    return files, total, same


@contextlib.contextmanager
def _sync_lock(kb, wait=True):
    """One sync per base at a time. Yields False when wait is off and another
    process holds it (a search then skips its sync instead of queueing)."""
    os.makedirs(KB_DIR, exist_ok=True)
    fh = open(os.path.join(KB_DIR, "sync-%s.lock" % kb), "w")
    try:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True
    finally:
        fh.close()


def cmd_add(args):
    _valid_kb(args.name)
    exclude = list(args.exclude or [])
    cwd = os.getcwd()
    con = _db()
    pairs = []
    for given in args.paths:
        for f in _gather([given]):
            key = _key(f, given, cwd)
            if not _excluded(key, exclude):
                pairs.append((key, f))
    if not pairs:
        sys.exit("no text files found in the given paths")
    pairs = _resolve_keys(con, args.name, pairs)
    with _sync_lock(args.name), Embedder() as emb:
        files, total, same = _update(con, emb, args.name, pairs, args.force)
    for given in args.paths:
        full = given if os.path.isabs(given) else os.path.join(cwd, given)
        con.execute("INSERT OR REPLACE INTO roots VALUES (?,?,?,?,?)",
                    (args.name, os.path.realpath(full), given,
                     cwd, json.dumps(exclude)))
    con.commit()
    if files:
        _drop_vec(con, args.name)
    print(f"indexed {files} files, {total} chunks into '{args.name}'"
          + (f" ({same} unchanged)" if same else ""))


# A search indexes at most this many changed files itself, newest first, and
# names the rest; so a search (or an MCP call with a client timeout) never
# turns into a long re-index, and every search still makes progress.
AUTOSYNC_MAX_FILES = 20


def _sync(con, kb, emb=None, log=print, max_files=None):
    """Bring a base up to date with its files: index what is new or changed
    (by mtime and size) under the paths it was built from, and drop tracked
    files that were deleted. Cheap when nothing changed: one stat per file.
    Returns None when the base has no recorded paths, else (files, chunks,
    removed, unchanged, skipped). `emb` is an open Embedder to reuse; without
    one, one is started only if a file actually changed. Never removes
    anything when a root is missing, unreadable or suddenly empty (an
    unmounted disk is not a deleted file), and never removes chunks added
    before paths were recorded."""
    roots = con.execute("SELECT path, given, cwd, exclude FROM roots WHERE kb=?",
                        (kb,)).fetchall()
    if not roots:
        return None
    tracked = dict(con.execute("SELECT source, path FROM sources WHERE kb=?", (kb,)))
    pairs, seen, unsafe = [], set(), False
    for full, given, cwd, exclude in roots:
        if not os.path.exists(full) or (os.path.isdir(full) and not os.access(full, os.R_OK | os.X_OK)):
            unsafe = True
            continue
        found = _walk_root(given, cwd, json.loads(exclude or "[]"))
        if not found and any(p == full or p.startswith(full + os.sep)
                             for p in tracked.values()):
            unsafe = True
        for key, path in found:
            real = os.path.realpath(path)    # one file reached from two roots
            if real not in seen:
                seen.add(real)
                pairs.append((key, path))
    pairs = _resolve_keys(con, kb, pairs)
    seen = {k for k, _p in pairs}
    gone = []
    if unsafe:
        log(f"  a path of '{kb}' is missing or empty; nothing is removed this time")
    else:
        gone = [src for src in tracked if src not in seen]
    for src in gone:
        _forget(con, kb, src)
        log(f"  {src}: removed")
    files = total = skipped = 0
    stale = [(k, p) for k, p in pairs if _safe_stat(p) != _stat_row(con, kb, k)]
    if max_files is not None and len(stale) > max_files:
        # Newest first: the notes just written are the ones a search is most
        # likely after. The rest wait for the next search or `kb sync`.
        stale.sort(key=lambda kp: (_safe_stat(kp[1]) or (0, 0))[0], reverse=True)
        skipped, stale = len(stale) - max_files, stale[:max_files]
    if stale:
        if emb is not None:
            files, total, _same = _update(con, emb, kb, stale, log=log)
        else:
            with Embedder() as fresh:
                files, total, _same = _update(con, fresh, kb, stale, log=log)
    if files or gone:
        _drop_vec(con, kb)
    return files, total, len(gone), len(pairs) - len(stale) - skipped, skipped


def cmd_sync(args):
    _valid_kb(args.name)
    with _sync_lock(args.name):
        res = _sync(_db(), args.name)
    if res is None:
        sys.exit(f"'{args.name}' has no recorded paths: run 'fxlla kb add "
                 f"{args.name} <paths>' once (unchanged files are skipped)")
    files, total, gone, same, _skipped = res
    print(f"synced '{args.name}': {files} files indexed ({total} chunks), "
          f"{gone} removed, {same} unchanged")


def _safe_stat(path):
    try:
        return _stat_key(path)
    except OSError:
        return None


def _stat_row(con, kb, source):
    row = con.execute("SELECT mtime_ns, size FROM sources WHERE kb=? AND source=?",
                      (kb, source)).fetchone()
    return tuple(row) if row else None


# Chunk text is stored alongside the vector, so switching models re-embeds what
# is already in the table instead of re-reading sources that may have moved or
# changed since. Batched to keep one request from carrying a whole base.
_REINDEX_BATCH = 64


def cmd_reindex(args):
    _valid_kb(args.name)
    con = _db()
    rows = con.execute(
        "SELECT rowid, text FROM chunks WHERE kb=? ORDER BY rowid", (args.name,)
    ).fetchall()
    if not rows:
        sys.exit(f"knowledge base '{args.name}' is empty")
    before = _kb_dim(con, args.name)
    done = 0
    # One transaction: a base half re-embedded holds two widths at once, and
    # _kb_dim reads whichever row comes first, so an interrupted run would leave
    # a store that lies about itself. Committing once makes a crash a no-op.
    with Embedder() as emb:
        for i in range(0, len(rows), _REINDEX_BATCH):
            batch = rows[i:i + _REINDEX_BATCH]
            vecs = emb.embed([text for _rid, text in batch])
            con.executemany(
                "UPDATE chunks SET emb=? WHERE rowid=?",
                [(_pack(v), rid) for (rid, _t), v in zip(batch, vecs)])
            done += len(batch)
            print(f"  {done}/{len(rows)} chunks", flush=True)
    # The vec0 table bakes its width in at creation, so a width change makes the
    # existing index unusable. Dropping it inside the same transaction leaves the
    # next search to rebuild it from the new vectors.
    _load_vec_raw(con)
    try:
        con.execute("DROP TABLE IF EXISTS %s" % _vec_table(args.name))
    except sqlite3.OperationalError:
        pass
    con.commit()
    after = _kb_dim(con, args.name)
    change = f"{before} -> {after} dimensions" if before != after else f"{after} dimensions"
    print(f"reindexed {len(rows)} chunks in '{args.name}' with {EMBED_ALIAS} ({change})")


def _unpack(blob):
    return struct.unpack(f"{len(blob) // 4}f", blob)


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


# Loads the sqlite-vec extension into a connection regardless of FXLLA_KB_INDEX.
# Returns the module on success, else None. Used by maintenance paths (rm) that
# must touch a vec0 table even when the index is not the active search backend.
def _load_vec_raw(con):
    try:
        import sqlite_vec
    except Exception:
        return None
    try:
        con.enable_load_extension(True)
        sqlite_vec.load(con)
        con.enable_load_extension(False)
    except Exception:
        return None
    return sqlite_vec


# Loads sqlite-vec only when the index is opted in (FXLLA_KB_INDEX) and a python
# that permits loading extensions is in use (e.g. `uv run --with sqlite-vec`).
# Returns None otherwise, so the caller falls back to the brute-force scan.
def _load_vec(con):
    if not _index_enabled():
        return None
    return _load_vec_raw(con)


def _vec_table(kb):
    # kb is validated against [A-Za-z0-9._-]+, so double-quoting is safe.
    return '"vec_%s"' % kb.replace('"', '')


# Rebuilds a per-kb vec0 index from the chunks table when it is missing or stale
# (row count differs). The chunks table stays the source of truth; the index only
# stores each chunk's rowid and embedding, so a rebuild never re-embeds anything.
def _ensure_vec_index(con, vec, kb):
    rows = con.execute("SELECT rowid, emb FROM chunks WHERE kb=?", (kb,)).fetchall()
    if not rows:
        return 0
    table = _vec_table(kb)
    dim = len(rows[0][1]) // 4
    try:
        have = con.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
    except sqlite3.OperationalError:
        have = None
    if have == len(rows):
        return dim
    con.execute("DROP TABLE IF EXISTS %s" % table)
    con.execute(
        "CREATE VIRTUAL TABLE %s USING vec0(embedding float[%d] distance_metric=cosine)"
        % (table, dim)
    )
    con.executemany(
        "INSERT INTO %s(rowid, embedding) VALUES (?, ?)" % table,
        [(rid, vec.serialize_float32(list(_unpack(blob)))) for rid, blob in rows],
    )
    con.commit()
    return dim


# KNN search through the vec0 index. Cosine distance is 1 - cosine similarity, so
# the reported score matches the brute-force _cosine path.
def _search_indexed(con, vec, kb, qv, k):
    _ensure_vec_index(con, vec, kb)
    table = _vec_table(kb)
    hits = con.execute(
        "SELECT rowid, distance FROM %s WHERE embedding MATCH ? AND k = ? "
        "ORDER BY distance" % table,
        (vec.serialize_float32(list(qv)), k),
    ).fetchall()
    out = []
    for rowid, distance in hits:
        row = con.execute(
            "SELECT source, idx, text FROM chunks WHERE rowid=?", (rowid,)
        ).fetchone()
        if row:
            out.append((1.0 - distance, row[0], row[1], row[2]))
    return out


# Ranked hits for one query vector. `vec` is the loaded sqlite-vec module or
# None; the caller loads it once rather than per query, which matters when a
# whole eval run goes through here.
def _top_k(con, kb, qv, k, vec):
    if vec is not None:
        return _search_indexed(con, vec, kb, qv, k)
    rows = con.execute(
        "SELECT source, idx, text, emb FROM chunks WHERE kb=?", (kb,)).fetchall()
    scored = [
        (_cosine(qv, _unpack(blob)), source, idx, text)
        for source, idx, text, blob in rows
    ]
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:k]


# Exact names: source references (host.rs:4166), hex addresses (0x1940),
# names with an underscore (FUN_1443c50a0, PS_DeferredPedTexturedNC,
# VICTORY_MEM_DIRECT, __init__), letters with at least four digits (f1834) and
# camelCase inside a word (RwLock). Similarity search alone ranks these
# poorly: every hex address embeds like every other one. Short tokens such as
# x86, mp4 or h264 are words, not names, and are left to similarity. ASCII
# only, because SQLite's lower() folds ASCII only.
_IDENT = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"[A-Za-z0-9_-]+\.[A-Za-z]{1,6}:[0-9]+"
    r"|0x[0-9A-Fa-f]+"
    r"|[A-Za-z0-9]*_[A-Za-z0-9_]*"
    r"|(?=(?:[A-Za-z]*[0-9]){4})[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*"
    r"|[A-Za-z0-9]*[a-z][A-Z][A-Za-z0-9]*"
    r")(?![A-Za-z0-9_])")


def _identifiers(query):
    seen, out = set(), []
    for tok in _IDENT.findall(query):
        if len(tok.strip("_")) >= 3 and tok.lower() not in seen:
            seen.add(tok.lower())
            out.append(tok)
    return out


def _has_name(text, tok):
    """tok in text as a whole name: 0x1940 does not match 0x19400."""
    return re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(tok),
                     text, re.I) is not None


def _search(con, kb, query, qv, k, vec):
    """Similarity search, with chunks that contain the query's exact names
    (see _IDENT) ranked first. Ranking is by the share of those names a chunk
    contains, then by similarity; a query without such names is plain
    similarity search. Exact matches are found with SQL, so a name that
    similarity would never surface still comes back."""
    idents = _identifiers(query)
    if not idents:
        return _top_k(con, kb, qv, k, vec)
    pool = {(src, idx): (s, txt) for s, src, idx, txt in
            _top_k(con, kb, qv, max(k * 10, 50), vec)}
    for tok in idents:
        rows = con.execute(
            "SELECT source, idx, text, emb FROM chunks WHERE kb=? "
            "AND instr(lower(text), ?) > 0 LIMIT 2000", (kb, tok.lower())).fetchall()
        for src, idx, txt, blob in rows:
            if (src, idx) not in pool:
                pool[(src, idx)] = (_cosine(qv, _unpack(blob)), txt)
    ranked = []
    for (src, idx), (s, txt) in pool.items():
        share = sum(1 for t in idents if _has_name(txt, t)) / len(idents)
        ranked.append((share, s, src, idx, txt))
    ranked.sort(key=lambda r: (r[0], r[1]), reverse=True)
    return [(s, src, idx, txt) for _share, s, src, idx, txt in ranked[:k]]


def _autosync(con, kb, emb):
    """The sync a search runs first. It must never cost the search itself: a
    busy lock skips it, a large backlog is left to `kb sync`, and any failure
    is reported on stderr and the search goes on."""
    try:
        with _sync_lock(kb, wait=False) as got:
            if not got:
                return
            res = _sync(con, kb, emb, log=lambda _msg: None,
                        max_files=AUTOSYNC_MAX_FILES)
        if res and res[4]:
            print(f"kb: indexed the {AUTOSYNC_MAX_FILES} newest changed files in "
                  f"'{kb}'; {res[4]} more wait for 'fxlla kb sync {kb}'",
                  file=sys.stderr)
    except (Exception, SystemExit) as exc:
        print(f"kb: sync before search skipped ({type(exc).__name__})", file=sys.stderr)


def cmd_search(args):
    _valid_kb(args.name)
    con = _db()
    n = con.execute("SELECT COUNT(*) FROM chunks WHERE kb=?", (args.name,)).fetchone()[0]
    if not n:
        sys.exit(f"knowledge base '{args.name}' is empty")
    with Embedder() as emb:
        _note(embed_cold=bool(emb.started))
        # Notes change every few minutes; a search should see them without a
        # manual sync. When nothing changed this is one stat per file.
        if os.environ.get("FXLLA_KB_AUTOSYNC", "1").lower() not in ("0", "false", "no", "off"):
            _autosync(con, args.name, emb)
        qv = emb.embed_query(args.query)
    _require_dim(con, args.name, qv)
    top = _search(con, args.name, args.query, qv, args.k, _load_vec(con))
    _note(hits=len(top), top_score=round(top[0][0], 4) if top else None)
    if args.json:
        print(json.dumps([
            {"score": round(s, 4), "source": src, "chunk": idx, "text": txt}
            for s, src, idx, txt in top
        ]))
        return
    for score, source, idx, text in top:
        print(f"[{score:.3f}] {source}#{idx}")
        if args.full:
            print("\n".join("  " + line for line in text.splitlines()))
            print()
        else:
            print("  " + " ".join(text.split())[:200])


# Retrieval quality, so switching embedding models is a measurement rather than a
# guess. The corpus is the repository's own documentation: real prose about
# distinct topics, nothing invented, nothing fetched.
EVAL_SET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_set.json")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Its own base, so a run never disturbs a real one. Dropped again at the end.
EVAL_KB = "_eval"


def _eval_index(con, emb, files):
    con.execute("DELETE FROM chunks WHERE kb=?", (EVAL_KB,))
    _load_vec_raw(con)
    try:
        con.execute("DROP TABLE IF EXISTS %s" % _vec_table(EVAL_KB))
    except sqlite3.OperationalError:
        pass
    total = 0
    for path in files:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            chunks = chunk_document(fh.read(), path)
        if not chunks:
            continue
        vecs = emb.embed(chunks)
        con.executemany(
            "INSERT INTO chunks VALUES (?,?,?,?,?)",
            [(EVAL_KB, path, i, c, _pack(v))
             for i, (c, v) in enumerate(zip(chunks, vecs))])
        total += len(chunks)
    con.commit()
    return total


def _eval_drop(con):
    con.execute("DELETE FROM chunks WHERE kb=?", (EVAL_KB,))
    _load_vec_raw(con)
    try:
        con.execute("DROP TABLE IF EXISTS %s" % _vec_table(EVAL_KB))
    except sqlite3.OperationalError:
        pass
    con.commit()


def _corpus_fingerprint(files):
    """Short digest of the corpus, so two runs can be told apart.

    The corpus is live documentation: editing it moves every score. Reporting the
    fingerprint turns "are these two numbers comparable" from a judgement call
    into a string comparison.
    """
    digest = hashlib.sha256()
    for path in files:
        with open(path, "rb") as fh:
            digest.update(fh.read())
    return digest.hexdigest()[:12]


def cmd_eval(args):
    with open(EVAL_SET, encoding="utf-8") as fh:
        spec = json.load(fh)
    files = [os.path.join(REPO_ROOT, rel) for rel in spec["corpus"]]
    missing = [rel for rel, path in zip(spec["corpus"], files) if not os.path.isfile(path)]
    if missing:
        sys.exit("the eval corpus is missing %s. It is this repository's own "
                 "documentation, so run this from a checkout." % ", ".join(missing))
    queries = spec["queries"]

    con = _db()
    model = _embed_model()
    started = time.monotonic()
    with Embedder() as emb:
        chunks = _eval_index(con, emb, files)
        indexed = time.monotonic() - started
        vec = _load_vec(con)
        results, latencies = [], []
        for item in queries:
            begin = time.monotonic()
            qv = emb.embed_query(item["q"])
            # Similarity only: eval compares embedding models, so exact-name
            # ranking would blur the difference it exists to show.
            hits = _top_k(con, EVAL_KB, qv, args.k, vec)
            latencies.append(time.monotonic() - begin)
            ranked = [os.path.relpath(src, REPO_ROOT) for _s, src, _i, _t in hits]
            rank = next((i for i, src in enumerate(ranked, 1)
                         if src in item["expect"]), None)
            results.append({"query": item["q"], "expect": item["expect"],
                            "rank": rank, "top": ranked[:3]})
    dim = _kb_dim(con, EVAL_KB)
    if not args.keep:
        _eval_drop(con)

    n = len(results)
    at1 = sum(1 for r in results if r["rank"] == 1)
    atk = sum(1 for r in results if r["rank"] is not None)
    mrr = sum(1.0 / r["rank"] for r in results if r["rank"]) / n if n else 0.0
    latencies.sort()
    median = latencies[len(latencies) // 2] if latencies else 0.0
    summary = {
        "model": EMBED_ALIAS,
        "weights": os.path.basename(model) if model else None,
        "dimensions": dim,
        "corpus": _corpus_fingerprint(files),
        "files": len(files), "chunks": chunks,
        "index_seconds": round(indexed, 2),
        "queries": n, "k": args.k,
        "recall_at_1": round(at1 / n, 3) if n else 0.0,
        "recall_at_k": round(atk / n, 3) if n else 0.0,
        "mrr": round(mrr, 3),
        "median_query_seconds": round(median, 3),
    }
    if args.json:
        print(json.dumps({"summary": summary, "results": results}, indent=2))
        return

    print(f"model:    {EMBED_ALIAS} ({summary['weights']}, {dim} dimensions)")
    print(f"corpus:   {len(files)} files, {chunks} chunks, "
          f"fingerprint {summary['corpus']}, indexed in {indexed:.1f}s")
    print(f"queries:  {n} (k={args.k})")
    print(f"recall@1: {at1}/{n} ({at1 / n:.0%})" if n else "recall@1: n/a")
    print(f"recall@{args.k}: {atk}/{n} ({atk / n:.0%})" if n else "")
    print(f"MRR:      {mrr:.3f}")
    print(f"latency:  {median * 1000:.0f} ms median per query")
    misses = [r for r in results if r["rank"] is None]
    if misses:
        print(f"\n{len(misses)} miss(es):")
        for r in misses:
            print(f"  {r['query']}")
            print(f"    wanted {' or '.join(r['expect'])}, got {', '.join(r['top'])}")
    print("\nThese numbers rank models against each other on one corpus. The "
          "corpus is the repository's own docs, so editing them moves every "
          "score: compare two runs only when the fingerprint matches.")


# The basename of what was added; with several paths there is no single source.
def _add_source(args):
    paths = getattr(args, "paths", None) or []
    return (os.path.basename(os.path.realpath(paths[0])) or None) if len(paths) == 1 else None


def main():
    p = argparse.ArgumentParser(prog="fxlla-rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ls")
    rm = sub.add_parser("rm")
    rm.add_argument("name")
    ad = sub.add_parser("add")
    ad.add_argument("name")
    ad.add_argument("paths", nargs="+")
    ad.add_argument("--exclude", action="append", metavar="GLOB",
                    help="skip files matching GLOB (path or basename); repeatable")
    ad.add_argument("--force", action="store_true",
                    help="re-index files even when their mtime and size are unchanged")
    sy = sub.add_parser("sync")
    sy.add_argument("name")
    se = sub.add_parser("search")
    se.add_argument("name")
    se.add_argument("query")
    se.add_argument("-k", type=int, default=5)
    se.add_argument("-j", "--json", action="store_true")
    se.add_argument("-n", "--full", action="store_true",
                    help="print each hit's whole chunk instead of 200 characters")
    ri = sub.add_parser("reindex")
    ri.add_argument("name")
    ev = sub.add_parser("eval")
    ev.add_argument("-k", type=int, default=5)
    ev.add_argument("-j", "--json", action="store_true")
    ev.add_argument("--keep", action="store_true",
                    help="leave the eval knowledge base in place for inspection")
    args = p.parse_args()
    run = {"ls": cmd_ls, "rm": cmd_rm, "add": cmd_add, "sync": cmd_sync,
           "search": cmd_search,
           "reindex": cmd_reindex, "eval": cmd_eval}[args.cmd]
    base = {"kb": args.name} if hasattr(args, "name") else {}
    defaults = {
        "search": dict(base, hits=0, top_score=None, embed_cold=False),
        "add": dict(base, source=_add_source(args), chunks_added=0),
        "rm": dict(base, source=None),
    }.get(args.cmd)
    if defaults is None:
        run(args)
        return
    with _recorded(args.cmd, defaults):
        run(args)


if __name__ == "__main__":
    if not STORE or not os.path.isdir(STORE):
        sys.exit("FXLLA_STORE is not set or does not exist")
    main()
