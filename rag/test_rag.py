import contextlib
import http.server
import importlib
import io
import json
import re
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import sqlite3
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
core = importlib.import_module("core")
mcp_server = importlib.import_module("rag_mcp")

try:
    import sqlite_vec  # noqa: F401
    _HAVE_VEC = True
except Exception:
    _HAVE_VEC = False


class TestCore(unittest.TestCase):
    def test_chunk_overlap(self):
        self.assertEqual(len(core.chunk_text("x" * 2000, size=800, overlap=120)), 3)

    def test_chunk_empty(self):
        self.assertEqual(core.chunk_text("   "), [])

    def test_cosine(self):
        self.assertAlmostEqual(core._cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(core._cosine([1, 0], [0, 1]), 0.0)
        self.assertEqual(core._cosine([0, 0], [1, 1]), 0.0)

    def test_pack_roundtrip(self):
        v = [0.1, 0.2, 0.3]
        self.assertEqual([round(x, 4) for x in core._unpack(core._pack(v))], v)

    def test_index_enabled(self):
        for on in ("1", "true", "YES", "On"):
            os.environ["FXLLA_KB_INDEX"] = on
            self.assertTrue(core._index_enabled())
        for off in ("", "0", "false", "no"):
            os.environ["FXLLA_KB_INDEX"] = off
            self.assertFalse(core._index_enabled())
        os.environ.pop("FXLLA_KB_INDEX", None)

    def test_vec_table_quoted(self):
        self.assertEqual(core._vec_table("my.kb-1"), '"vec_my.kb-1"')

    def test_load_vec_disabled_returns_none(self):
        # With the index off, _load_vec never touches the extension.
        os.environ.pop("FXLLA_KB_INDEX", None)
        con = sqlite3.connect(":memory:")
        self.assertIsNone(core._load_vec(con))


class TestChunkDocument(unittest.TestCase):
    def test_every_markdown_chunk_names_file_and_heading_trail(self):
        text = ("# Notes\n\nintro\n\n## Q3. Water query\n\n" + "filler. " * 300
                + "\n\nthe copy must land by CPU frame N+2.\n")
        chunks = core.chunk_document(text, "notes/answers.md")
        fact = [c for c in chunks if "N+2" in c]
        self.assertEqual(len(fact), 1)
        self.assertTrue(fact[0].startswith("answers.md > Notes > Q3. Water query\n"))
        self.assertTrue(all(c.startswith("answers.md > Notes") for c in chunks))

    def test_heading_trail_pops_to_the_right_level(self):
        text = "# A\n## B\nb body\n### C\nc body\n## D\nd body\n"
        heads = [c.split("\n")[0] for c in core.chunk_document(text, "x.md")]
        self.assertEqual(heads, ["x.md > A > B", "x.md > A > B > C", "x.md > A > D"])

    def test_heading_inside_code_fence_is_not_a_heading(self):
        text = "# A\n```\n# not a heading\n```\nafter\n"
        chunks = core.chunk_document(text, "x.md")
        self.assertEqual(len(chunks), 1)
        self.assertIn("# not a heading", chunks[0])
        self.assertTrue(chunks[0].startswith("x.md > A\n"))

    def test_backtick_line_inside_tilde_fence_does_not_close_it(self):
        text = "~~~\n# in\n```\n# still in\n~~~\n# out\nbody\n"
        heads = [c.split("\n")[0] for c in core.chunk_document(text, "a.md")]
        self.assertEqual(heads, ["a.md", "a.md > out"])

    def test_skipped_heading_level(self):
        text = "# A\n### C\nc body\n"
        self.assertEqual(core.chunk_document(text, "x.md"), ["x.md > A > C\nc body"])

    def test_paragraphs_pack_up_to_size_and_long_ones_window(self):
        size = core.CHUNK_SIZE
        paras = ["P%d " % i + "w" * (size // 3) for i in range(6)]
        chunks = core.chunk_document("# H\n\n" + "\n\n".join(paras), "x.md")
        bodies = [c.split("\n", 1)[1] for c in chunks]
        self.assertTrue(all(len(b) <= size for b in bodies))
        self.assertEqual(sorted(re.findall(r"P\d", "".join(bodies))),
                         ["P%d" % i for i in range(6)])   # none lost or doubled
        long_doc = core.chunk_document("# H\n\n" + "z" * (size * 3), "x.md")
        self.assertGreaterEqual(len(long_doc), 3)

    def test_long_list_keeps_each_entry_whole(self):
        items = ["- entry %02d " % i + "v" * 90 for i in range(40)]
        chunks = core.chunk_document("# Log\n" + "\n".join(items), "s.md")
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            for line in c.split("\n")[1:]:
                self.assertIn(line, items)   # never cut mid-entry
        joined = "\n".join(c.split("\n", 1)[1] for c in chunks)
        self.assertEqual(joined.split("\n"), items)   # none lost or doubled

    def test_long_table_repeats_its_header_rows(self):
        head = "| id | what |\n|---|---|"
        rows = ["| T%02d | " % i + "x" * 100 + " |" for i in range(30)]
        chunks = core.chunk_document("# Board\n" + head + "\n" + "\n".join(rows), "s.md")
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertTrue(c.split("\n", 1)[1].startswith(head + "\n"))
        found = [r for c in chunks for r in c.split("\n") if r.startswith("| T")]
        self.assertEqual(found, rows)

    def test_one_line_longer_than_size_still_windows(self):
        line = "q" * (core.CHUNK_SIZE * 3)
        chunks = core.chunk_document("# H\n" + line + "\nshort", "s.md")
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(len(c.split("\n", 1)[1]) <= core.CHUNK_SIZE for c in chunks))

    def test_non_markdown_keeps_windows_with_file_name(self):
        chunks = core.chunk_document("a\tb\n" * 1000, "title-db/facts.tsv")
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.startswith("facts.tsv\n") for c in chunks))

    def test_empty_inputs(self):
        self.assertEqual(core.chunk_document("   ", "x.md"), [])
        self.assertEqual(core.chunk_document("", "x.txt"), [])
        self.assertEqual(core.chunk_document("# Only a heading\n", "x.md"), [])


class TestQueryPrefix(unittest.TestCase):
    def test_qwen3_gets_instruction(self):
        p = core.query_prefix("/s/models/embed-qwen3/Qwen3-Embedding-0.6B-Q8_0.gguf")
        self.assertTrue(p.startswith("Instruct: "))
        self.assertTrue(p.endswith("\nQuery: "))

    def test_other_models_unprefixed(self):
        # nomic and embeddinggemma need a prefix on both sides; query-only
        # would skew them, so they get none.
        for path in ("/s/models/embed/nomic-embed-text-v1.5.Q5_K_M.gguf",
                     "/s/models/embed-gemma/embeddinggemma-300M-Q8_0.gguf",
                     "", None):
            self.assertEqual(core.query_prefix(path), "")

    def test_embed_query_sends_prefixed_text(self):
        emb = core.Embedder()
        emb.model_path = "/x/Qwen3-Embedding-0.6B-Q8_0.gguf"
        sent = []
        emb._post = lambda texts: sent.extend(texts) or [[1.0, 0.0]]
        self.assertEqual(emb.embed_query("shaders"), [1.0, 0.0])
        self.assertEqual(sent, [core.query_prefix(emb.model_path) + "shaders"])

    def test_documents_are_not_prefixed(self):
        emb = core.Embedder()
        emb.model_path = "/x/Qwen3-Embedding-0.6B-Q8_0.gguf"
        sent = []
        emb._post = lambda texts: sent.extend(texts) or [[1.0]] * len(texts)
        emb.embed(["doc one", "doc two"])
        self.assertEqual(sent, ["doc one", "doc two"])


@unittest.skipUnless(_HAVE_VEC, "sqlite-vec not installed (run under uv run --with sqlite-vec)")
class TestVecIndex(unittest.TestCase):
    # Builds a tiny store directly (no embedder) and checks the KNN index
    # returns the same ordering as the brute-force cosine scan.
    def _con(self):
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE chunks (kb TEXT, source TEXT, idx INTEGER, text TEXT, emb BLOB)")
        vecs = {"a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0], "c": [0.9, 0.1, 0.0]}
        for i, (name, v) in enumerate(vecs.items()):
            con.execute("INSERT INTO chunks VALUES (?,?,?,?,?)",
                        ("k", name, i, name, core._pack(v)))
        con.commit()
        return con

    def test_indexed_matches_bruteforce(self):
        os.environ["FXLLA_KB_INDEX"] = "1"
        try:
            con = self._con()
            vec = core._load_vec(con)
            self.assertIsNotNone(vec)
            q = [1.0, 0.0, 0.0]
            top = core._search_indexed(con, vec, "k", q, 2)
            self.assertEqual([r[1] for r in top], ["a", "c"])
            self.assertAlmostEqual(top[0][0], 1.0, places=4)
        finally:
            os.environ.pop("FXLLA_KB_INDEX", None)

    def test_rebuild_on_stale(self):
        os.environ["FXLLA_KB_INDEX"] = "1"
        try:
            con = self._con()
            vec = core._load_vec(con)
            core._ensure_vec_index(con, vec, "k")
            self.assertEqual(con.execute('SELECT COUNT(*) FROM "vec_k"').fetchone()[0], 3)
            con.execute("INSERT INTO chunks VALUES (?,?,?,?,?)",
                        ("k", "d", 3, "d", core._pack([0.0, 0.0, 1.0])))
            con.commit()
            core._ensure_vec_index(con, vec, "k")
            self.assertEqual(con.execute('SELECT COUNT(*) FROM "vec_k"').fetchone()[0], 4)
        finally:
            os.environ.pop("FXLLA_KB_INDEX", None)


class _Health(http.server.BaseHTTPRequestHandler):
    """Answers /health like llama-server does, and /props when told which model.

    `model` None stands for a server that will not identify itself: another
    embedding server, or a build too old to answer /props.
    """
    model = None

    def do_GET(self):
        if self.path.startswith("/props") and self.model:
            body = json.dumps({"model_path": self.model}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200 if self.path.startswith("/health") else 404)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *_a):
        pass


@contextlib.contextmanager
def _fake_server(model=None):
    """A live health endpoint on a free port, standing in for llama-server."""
    handler = type("_H", (_Health,), {"model": model})
    srv = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    saved = core.EMBED_PORT
    core.EMBED_PORT = srv.server_address[1]
    try:
        yield core.EMBED_PORT
    finally:
        core.EMBED_PORT = saved
        srv.shutdown()
        srv.server_close()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestEmbedderLifecycle(unittest.TestCase):
    def test_a_slow_poll_interval_would_dominate_startup(self):
        # The regression this guards: the server was ready in ~0.17s but the poll
        # interval was one second, so the first probe missed it and every query
        # slept through a server that was already up. Asserting the constant is
        # not enough - it does not prove the loop uses it. This times the real
        # loop against a server that starts listening shortly after the spawn.
        port = _free_port()
        saved_port, saved_model = core.EMBED_PORT, core._embed_model
        saved_popen = core.subprocess.Popen
        # KB_DIR too: with FXLLA_STORE unset it is the relative path "kb", so
        # taking the startup lock littered a kb/embed.lock into whatever
        # directory the suite was run from.
        saved_kb = core.KB_DIR
        core.KB_DIR = tempfile.mkdtemp()
        core.EMBED_PORT = port
        core._embed_model = lambda: "/dev/null"

        class _Alive:
            def poll(self):
                return None
            def terminate(self):
                pass
            def wait(self, timeout=None):
                return 0

        srv = {}

        def _fake_popen(*_a, **_k):
            srv["argv"] = list(_a[0])
            def serve():
                time.sleep(0.15)  # what a real model load costs, roughly
                srv["s"] = http.server.HTTPServer(("127.0.0.1", port), _Health)
                srv["s"].serve_forever()
            threading.Thread(target=serve, daemon=True).start()
            return _Alive()

        core.subprocess.Popen = _fake_popen
        try:
            begin = time.monotonic()
            with core.Embedder():
                elapsed = time.monotonic() - begin
            # Ready at 0.15s. A one-second interval cannot come in under 0.6s.
            self.assertLess(elapsed, 0.6, "startup is dominated by the poll interval")
            # The default 512-token physical batch rejected a 523-token chunk
            # with HTTP 500 and aborted a whole `kb add`.
            argv = srv["argv"]
            self.assertEqual(argv[argv.index("-ub") + 1], "8192")
            self.assertEqual(argv[argv.index("-b") + 1], "8192")
        finally:
            core.EMBED_PORT, core._embed_model = saved_port, saved_model
            core.subprocess.Popen = saved_popen
            core.KB_DIR = saved_kb
            if "s" in srv:
                srv["s"].shutdown()
                srv["s"].server_close()

    def test_starting_a_server_takes_an_exclusive_lock(self):
        # Asserts the mechanism, not cross-process behaviour: a unit test cannot
        # race two interpreters. Without the lock, ten concurrent searches each
        # started a server and up to four in ten failed after losing the bind;
        # that was verified by running fifty real searches, not here.
        port = _free_port()
        saved = (core.EMBED_PORT, core._embed_model, core.subprocess.Popen,
                 core.fcntl.flock, core.KB_DIR)
        core.EMBED_PORT = port
        core._embed_model = lambda: "/dev/null"
        core.KB_DIR = tempfile.mkdtemp()
        modes = []
        core.fcntl.flock = lambda fh, mode: modes.append(mode)
        srv = {}

        class _Alive:
            def poll(self):
                return None
            def terminate(self):
                pass
            def wait(self, timeout=None):
                return 0

        def _fake_popen(*_a, **_k):
            def serve():
                time.sleep(0.05)
                srv["s"] = http.server.HTTPServer(("127.0.0.1", port), _Health)
                srv["s"].serve_forever()
            threading.Thread(target=serve, daemon=True).start()
            return _Alive()

        core.subprocess.Popen = _fake_popen
        try:
            with core.Embedder():
                pass
            self.assertIn(core.fcntl.LOCK_EX, modes, "spawning was not serialized")
        finally:
            (core.EMBED_PORT, core._embed_model, core.subprocess.Popen,
             core.fcntl.flock, core.KB_DIR) = saved
            if "s" in srv:
                srv["s"].shutdown()
                srv["s"].server_close()

    def test_the_server_is_started_without_forcing_a_pooling_mode(self):
        # Every embedding GGUF declares its own pooling_type and llama.cpp
        # honours it: nomic MEAN, bge CLS, qwen3-embedding LAST. Forcing mean was
        # right for nomic and silently wrong for the rest, and a badly pooled
        # vector is still a vector, so nothing downstream would have complained.
        # Measured before removing it: omitting the flag reproduces --pooling
        # mean bit for bit on nomic, while --pooling cls visibly differs.
        port = _free_port()
        saved = (core.EMBED_PORT, core._embed_model, core.subprocess.Popen,
                 core.KB_DIR)
        core.EMBED_PORT = port
        core._embed_model = lambda: "/dev/null"
        core.KB_DIR = tempfile.mkdtemp()
        seen = {}
        srv = {}

        class _Alive:
            def poll(self):
                return None
            def terminate(self):
                pass
            def wait(self, timeout=None):
                return 0

        def _fake_popen(argv, *_a, **_k):
            seen["argv"] = argv

            def serve():
                time.sleep(0.05)
                srv["s"] = http.server.HTTPServer(("127.0.0.1", port), _Health)
                srv["s"].serve_forever()
            threading.Thread(target=serve, daemon=True).start()
            return _Alive()

        core.subprocess.Popen = _fake_popen
        try:
            with core.Embedder():
                pass
            self.assertIn("llama-server", seen["argv"][0])
            self.assertNotIn("--pooling", seen["argv"])
        finally:
            (core.EMBED_PORT, core._embed_model, core.subprocess.Popen,
             core.KB_DIR) = saved
            if "s" in srv:
                srv["s"].shutdown()
                srv["s"].server_close()

    def test_ready_deadline_stays_generous(self):
        # A large embedding model on an external disk can take a while to load.
        # An earlier revision quietly halved this while fixing the interval.
        self.assertGreaterEqual(core._READY_TIMEOUT, 120.0)

    def test_health_timeout_tolerates_a_loaded_machine(self):
        # Too short a timeout reports a working-but-slow server as absent, which
        # then fails the query outright.
        self.assertGreaterEqual(core._HEALTH_TIMEOUT, 3.0)

    def test_healthy_is_false_when_nothing_listens(self):
        saved = core.EMBED_PORT
        core.EMBED_PORT = _free_port()
        try:
            self.assertFalse(core._server_healthy(timeout=0.5))
        finally:
            core.EMBED_PORT = saved

    def test_reuses_a_live_server_without_spawning(self):
        with _fake_server():
            saved = core.subprocess.Popen

            def _no(*_a, **_k):
                raise AssertionError("spawned a server while one was listening")

            core.subprocess.Popen = _no
            try:
                with core.Embedder() as emb:
                    self.assertIsNone(emb.proc)  # None means borrowed
            finally:
                core.subprocess.Popen = saved

    def test_borrowed_server_is_left_running(self):
        with _fake_server() as port:
            with core.Embedder():
                pass
            self.assertTrue(core._server_healthy(timeout=1.0), "killed a borrowed server")
            self.assertEqual(port, core.EMBED_PORT)

    def test_a_server_we_started_is_stopped(self):
        class _Spy:
            def __init__(self):
                self.terminated = False
            def terminate(self):
                self.terminated = True
            def wait(self, timeout=None):
                return 0

        emb = core.Embedder.__new__(core.Embedder)
        emb.proc, emb._lock = _Spy(), None
        emb.__exit__(None, None, None)
        self.assertTrue(emb.proc.terminated)

    def test_a_rejected_request_exits_with_a_message_not_a_traceback(self):
        # A server answering /health but rejecting /v1/embeddings is the shape of
        # a chat server on the embedding port. The MCP layer forwards stderr to a
        # model verbatim, so a traceback there is a 2 KB tool result.
        with _fake_server():  # _Health 404s on POST
            emb = core.Embedder.__new__(core.Embedder)
            emb.proc, emb._lock = None, None
            with self.assertRaises(SystemExit) as ctx:
                emb.embed(["x"])
            message = str(ctx.exception)
            # The hint only the dedicated HTTPError branch produces. Without it
            # the rejection falls through to the connection-reset retry, which
            # both wastes a round trip and reports the wrong cause.
            self.assertIn("--embeddings", message)
            self.assertLess(len(message), 400)


class TestDimensionGuard(unittest.TestCase):
    # A server for a different model returns a different width, and _cosine zips
    # to the shorter vector: no error, just meaningless scores, and on add a base
    # permanently holding two widths.
    def _con(self, dim):
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE chunks (kb TEXT, source TEXT, idx INTEGER, "
                    "text TEXT, emb BLOB)")
        con.execute("INSERT INTO chunks VALUES ('k','s',0,'t',?)",
                    (core._pack([0.1] * dim),))
        return con

    def test_reports_the_stored_width(self):
        self.assertEqual(core._kb_dim(self._con(768), "k"), 768)

    def test_none_for_an_empty_base(self):
        self.assertIsNone(core._kb_dim(self._con(768), "other"))

    def test_a_mismatch_refuses(self):
        with self.assertRaises(SystemExit) as ctx:
            core._require_dim(self._con(768), "k", [0.1] * 384)
        self.assertIn("384", str(ctx.exception))
        self.assertIn("768", str(ctx.exception))

    def test_a_match_passes(self):
        core._require_dim(self._con(768), "k", [0.1] * 768)

    def test_an_empty_base_accepts_any_width(self):
        core._require_dim(self._con(768), "fresh", [0.1] * 384)


class TestModelSelection(unittest.TestCase):
    # An alias names both the catalog entry and the directory `fxlla pull` made,
    # so selecting a model is selecting a directory.
    @contextlib.contextmanager
    def _selected(self, alias, store, explicit=True):
        saved = (core.EMBED_ALIAS, core._EMBED_ENV, core.STORE)
        core.EMBED_ALIAS, core._EMBED_ENV, core.STORE = (
            alias, alias if explicit else "", store)
        try:
            yield
        finally:
            core.EMBED_ALIAS, core._EMBED_ENV, core.STORE = saved

    def _dir(self, alias):
        root = tempfile.mkdtemp()
        directory = os.path.join(root, "models", alias)
        os.makedirs(directory)
        return root, directory

    def test_the_default_alias_keeps_the_original_directory(self):
        root, _d = self._dir("embed")
        with self._selected("embed", root, explicit=False):
            self.assertEqual(core._embed_dir(), os.path.join(root, "models", "embed"))

    def test_an_alias_selects_its_own_directory(self):
        root, _d = self._dir("embed-qwen3")
        with self._selected("embed-qwen3", root):
            self.assertTrue(core._embed_dir().endswith("models/embed-qwen3"))

    def test_an_alias_cannot_walk_out_of_the_store(self):
        # It is interpolated into a path, so a traversal would read weights from
        # anywhere on disk.
        for bad in ("../../etc", "..", ".", "a/b", "", "with space", "x;rm"):
            with self._selected(bad, "/tmp"):
                with self.assertRaises(SystemExit, msg=f"accepted {bad!r}"):
                    core._embed_dir()

    def test_entry_decides_when_a_directory_holds_two_quants(self):
        # Re-pulling a different quant leaves both files behind; the glob would
        # take whichever sorts first, which is not the one that was asked for.
        root, directory = self._dir("embed")
        for name in ("aaa-q4_k_m.gguf", "zzz-q8_0.gguf"):
            open(os.path.join(directory, name), "w").close()
        with open(os.path.join(directory, ".entry"), "w") as fh:
            fh.write("zzz-q8_0.gguf\n")
        with self._selected("embed", root):
            self.assertEqual(os.path.basename(core._embed_model()), "zzz-q8_0.gguf")

    def test_a_missing_entry_falls_back_to_the_glob(self):
        root, directory = self._dir("embed")
        open(os.path.join(directory, "only.gguf"), "w").close()
        with self._selected("embed", root):
            self.assertEqual(os.path.basename(core._embed_model()), "only.gguf")

    def test_a_stale_entry_falls_back_to_the_glob(self):
        # `.entry` survives a file being deleted by hand.
        root, directory = self._dir("embed")
        open(os.path.join(directory, "real.gguf"), "w").close()
        with open(os.path.join(directory, ".entry"), "w") as fh:
            fh.write("deleted.gguf")
        with self._selected("embed", root):
            self.assertEqual(os.path.basename(core._embed_model()), "real.gguf")

    def test_entry_cannot_point_outside_its_directory(self):
        # The traversal has to land on a file that really exists, or the check
        # passes for the wrong reason: a path to nowhere falls back to the glob
        # whether or not anything is guarding it.
        root, directory = self._dir("embed")
        open(os.path.join(directory, "real.gguf"), "w").close()
        open(os.path.join(root, "outside.gguf"), "w").close()
        with open(os.path.join(directory, ".entry"), "w") as fh:
            fh.write("../../outside.gguf")
        with self._selected("embed", root):
            chosen = core._embed_model()
        self.assertEqual(os.path.dirname(chosen), directory)
        self.assertEqual(os.path.basename(chosen), "real.gguf")

    def test_none_when_nothing_is_installed(self):
        root, _d = self._dir("embed")
        with self._selected("embed", root):
            self.assertIsNone(core._embed_model())


class TestServerIdentity(unittest.TestCase):
    # A server outlives the command that started it, so switching models leaves
    # the previous one listening. Verified against the real thing before this
    # existed: with no model installed at all, add and search both succeeded
    # against a borrowed server. nomic and embeddinggemma are both 768-dim and
    # qwen3-embedding and bge-large both 1024, so the width guard cannot see it.
    @contextlib.contextmanager
    def _running(self, path, explicit=""):
        # Both globals come from one variable at import, so a test that moves one
        # without the other is testing a state that cannot occur.
        saved = (core._server_model, core._EMBED_ENV, core.EMBED_ALIAS)
        core._server_model = lambda *_a, **_k: path
        core._EMBED_ENV = explicit
        core.EMBED_ALIAS = explicit or "embed"
        try:
            yield
        finally:
            core._server_model, core._EMBED_ENV, core.EMBED_ALIAS = saved

    def test_a_different_model_refuses(self):
        with self._running("/store/models/embed/nomic.gguf"):
            with self.assertRaises(SystemExit) as ctx:
                core._require_server_model("/store/models/embed-small/bge.gguf")
        message = str(ctx.exception)
        self.assertIn("nomic.gguf", message)
        self.assertIn("bge.gguf", message)
        self.assertIn("fxlla kb stop", message)  # the way out, not just the fault

    def test_the_same_model_passes(self):
        with self._running("/store/models/embed/nomic.gguf"):
            core._require_server_model("/store/models/embed/nomic.gguf")

    def test_the_same_model_reached_by_a_symlink_passes(self):
        # A store on an external disk is routinely reached through one.
        root = tempfile.mkdtemp()
        real = os.path.join(root, "real.gguf")
        open(real, "w").close()
        link = os.path.join(root, "link.gguf")
        os.symlink(real, link)
        with self._running(link):
            core._require_server_model(real)

    def test_a_server_that_will_not_identify_itself_is_allowed(self):
        # Someone pointing FXLLA_EMBED_PORT at their own embedding server is a
        # legitimate setup: unverifiable is not the same as wrong.
        with self._running(None):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                core._require_server_model("/store/models/embed/nomic.gguf")
        self.assertEqual(err.getvalue(), "")

    def test_it_says_so_when_a_model_was_actually_chosen(self):
        with self._running(None, explicit="embed-qwen3"):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                core._require_server_model("/store/models/embed-qwen3/q.gguf")
        self.assertIn("embed-qwen3", err.getvalue())

    def test_the_check_is_actually_wired_into_the_reuse_path(self):
        # Testing _require_server_model on its own proves nothing about whether
        # anyone calls it, and the reuse path is the only place it matters: this
        # goes through Embedder against a live server that names its model.
        saved = core._embed_model
        core._embed_model = lambda: "/store/models/embed-small/bge.gguf"
        try:
            with _fake_server(model="/store/models/embed/nomic.gguf"):
                with self.assertRaises(SystemExit) as ctx:
                    with core.Embedder():
                        pass
            self.assertIn("nomic.gguf", str(ctx.exception))
        finally:
            core._embed_model = saved

    def test_an_identified_server_with_nothing_installed_locally_is_allowed(self):
        # The pre-existing arrangement: no local weights, a server someone else
        # runs. Nothing was chosen, so there is nothing to contradict.
        with self._running("/somewhere/else.gguf"):
            core._require_server_model(None)


class TestReindex(unittest.TestCase):
    # Switching models makes every stored vector unusable. The chunk text is in
    # the table already, so re-embedding never re-reads sources that may have
    # moved or changed since.
    def _store(self, rows, dim=768):
        root = tempfile.mkdtemp()
        saved = (core.KB_DIR, core.DB_PATH)
        core.KB_DIR = os.path.join(root, "kb")
        os.makedirs(core.KB_DIR)
        core.DB_PATH = os.path.join(core.KB_DIR, "kb.db")
        con = core._db()
        con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?)",
                        [("k", "s.md", i, f"chunk {i}", core._pack([0.1] * dim))
                         for i in range(rows)])
        con.commit()
        con.close()
        return saved

    @staticmethod
    def _fake(dim, fail_after=None):
        class _E:
            calls = 0

            def __enter__(self_):
                return self_

            def __exit__(self_, *_a):
                return False

            def embed(self_, texts):
                _E.calls += 1
                if fail_after is not None and _E.calls > fail_after:
                    raise RuntimeError("server died")
                return [[0.25] * dim for _ in texts]
        return _E

    @contextlib.contextmanager
    def _patched(self, embedder):
        # Its per-batch progress is worth having on a base that takes minutes,
        # and worth swallowing here.
        saved = core.Embedder
        core.Embedder = embedder
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                yield
        finally:
            core.Embedder = saved

    def _widths(self):
        con = sqlite3.connect(core.DB_PATH)
        try:
            return [n // 4 for (n,) in con.execute(
                "SELECT length(emb) FROM chunks WHERE kb='k'")]
        finally:
            con.close()

    def test_every_vector_is_rewritten_at_the_new_width(self):
        saved = self._store(10)
        try:
            with self._patched(self._fake(384)):
                core.cmd_reindex(core.argparse.Namespace(name="k"))
            self.assertEqual(self._widths(), [384] * 10)
        finally:
            core.KB_DIR, core.DB_PATH = saved

    def test_the_text_is_left_alone(self):
        saved = self._store(4)
        try:
            with self._patched(self._fake(384)):
                core.cmd_reindex(core.argparse.Namespace(name="k"))
            con = sqlite3.connect(core.DB_PATH)
            texts = [t for (t,) in con.execute(
                "SELECT text FROM chunks WHERE kb='k' ORDER BY idx")]
            con.close()
            self.assertEqual(texts, [f"chunk {i}" for i in range(4)])
        finally:
            core.KB_DIR, core.DB_PATH = saved

    def test_it_batches_instead_of_sending_one_huge_request(self):
        saved = self._store(core._REINDEX_BATCH * 2 + 1)
        try:
            fake = self._fake(384)
            with self._patched(fake):
                core.cmd_reindex(core.argparse.Namespace(name="k"))
            self.assertEqual(fake.calls, 3)
        finally:
            core.KB_DIR, core.DB_PATH = saved

    def test_an_interrupted_run_leaves_the_base_untouched(self):
        # Half a base holds two widths at once and _kb_dim reads whichever row
        # comes first, so a partial write is a store that lies about itself.
        # This is the assertion behind the single-transaction comment.
        saved = self._store(core._REINDEX_BATCH * 2)
        try:
            with self._patched(self._fake(384, fail_after=1)):
                with self.assertRaises(RuntimeError):
                    core.cmd_reindex(core.argparse.Namespace(name="k"))
            self.assertEqual(set(self._widths()), {768}, "a partial reindex landed")
        finally:
            core.KB_DIR, core.DB_PATH = saved

    def test_an_empty_base_is_refused(self):
        saved = self._store(0)
        try:
            with self.assertRaises(SystemExit):
                core.cmd_reindex(core.argparse.Namespace(name="absent"))
        finally:
            core.KB_DIR, core.DB_PATH = saved


class TestEvalSet(unittest.TestCase):
    # The golden set is hand written, so the cheap structural mistakes are the
    # likely ones: a path typo, an expectation naming a file nobody indexes.
    @classmethod
    def setUpClass(cls):
        with open(core.EVAL_SET, encoding="utf-8") as fh:
            cls.spec = json.load(fh)

    def test_every_corpus_file_exists(self):
        for rel in self.spec["corpus"]:
            self.assertTrue(os.path.isfile(os.path.join(core.REPO_ROOT, rel)), rel)

    def test_every_expected_file_is_in_the_corpus(self):
        corpus = set(self.spec["corpus"])
        for item in self.spec["queries"]:
            for rel in item["expect"]:
                self.assertIn(rel, corpus, f"{rel} is expected but never indexed")

    def test_queries_are_distinct(self):
        queries = [item["q"] for item in self.spec["queries"]]
        self.assertEqual(len(queries), len(set(queries)))

    def test_every_query_expects_something(self):
        for item in self.spec["queries"]:
            self.assertTrue(item["expect"], item["q"])


class _FakeEmbedder:
    """Stands in for Embedder: no server, a fixed 3-wide vector per text."""
    started = False

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        pass

    def embed(self, texts):
        return [[1.0, 0.0, 0.5] for _ in texts]

    queries = []

    def embed_query(self, query):
        _FakeEmbedder.queries.append(query)
        return self.embed([query])[0]


class _FakeColdEmbedder(_FakeEmbedder):
    started = True


class TestKbSync(unittest.TestCase):
    """kb add skips unchanged files and records its paths; kb sync indexes new
    and changed files and drops deleted or excluded ones."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        saved = (core.KB_DIR, core.DB_PATH, core.Embedder,
                 os.environ.get("FXLLA_STATE_DIR"), os.getcwd())
        def restore():
            core.KB_DIR, core.DB_PATH, core.Embedder = saved[:3]
            if saved[3] is None:
                os.environ.pop("FXLLA_STATE_DIR", None)
            else:
                os.environ["FXLLA_STATE_DIR"] = saved[3]
            os.chdir(saved[4])
        self.addCleanup(restore)
        core.KB_DIR = os.path.join(self.tmp, "kb")
        core.DB_PATH = os.path.join(core.KB_DIR, "kb.db")
        core.Embedder = _FakeEmbedder
        os.environ["FXLLA_STATE_DIR"] = os.path.join(self.tmp, "state")
        self.root = os.path.join(self.tmp, "proj")
        os.makedirs(os.path.join(self.root, "notes", "data"))
        self._write("notes/a.md", "# A\nalpha text\n")
        self._write("notes/b.md", "# B\nbeta text\n")
        self._write("notes/data/rows.json", '{"x": 1}')
        os.chdir(self.root)

    def _write(self, rel, text, bump=0):
        path = os.path.join(self.root, rel)
        with open(path, "w") as f:
            f.write(text)
        if bump:
            st = os.stat(path)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + bump))

    def _run(self, *argv):
        out = io.StringIO()
        saved = sys.argv
        sys.argv = ["core.py"] + list(argv)
        code = None
        try:
            with contextlib.redirect_stdout(out):
                try:
                    core.main()
                except SystemExit as e:
                    code = e.code
        finally:
            sys.argv = saved
        return out.getvalue(), code

    def _sources(self):
        con = sqlite3.connect(core.DB_PATH)
        try:
            return sorted(r[0] for r in con.execute(
                "SELECT DISTINCT source FROM chunks WHERE kb='k'"))
        finally:
            con.close()

    def test_exclude_glob_on_path(self):
        self._run("add", "k", "notes", "--exclude", "notes/data/*.json")
        self.assertEqual(self._sources(), ["notes/a.md", "notes/b.md"])

    def test_add_skips_unchanged_unless_forced(self):
        self._run("add", "k", "notes")
        out, _ = self._run("add", "k", "notes")
        self.assertIn("indexed 0 files", out)
        self.assertIn("unchanged", out)
        out, _ = self._run("add", "k", "notes", "--force")
        self.assertIn("indexed 3 files", out)

    def test_sync_picks_up_new_changed_and_deleted_files(self):
        self._run("add", "k", "notes", "--exclude", "*.json")
        self._write("notes/c.md", "# C\ngamma\n")              # new
        self._write("notes/a.md", "# A\nalpha CHANGED\n", 10**9)  # changed
        os.remove(os.path.join(self.root, "notes", "b.md"))       # deleted
        os.chdir(self.tmp)            # sync must not depend on the cwd
        out, code = self._run("sync", "k")
        self.assertIsNone(code)
        self.assertIn("2 files indexed", out)
        self.assertIn("1 removed", out)
        self.assertEqual(self._sources(), ["notes/a.md", "notes/c.md"])
        con = sqlite3.connect(core.DB_PATH)
        text = con.execute("SELECT text FROM chunks WHERE source='notes/a.md'").fetchone()[0]
        con.close()
        self.assertIn("CHANGED", text)

    def test_sync_noop_does_not_start_the_embedder(self):
        self._run("add", "k", "notes")
        class _Boom(_FakeEmbedder):
            def __enter__(self):
                raise AssertionError("embedder started for a no-op sync")
        core.Embedder = _Boom
        out, code = self._run("sync", "k")
        self.assertIsNone(code)
        self.assertIn("0 files indexed", out)

    def test_sync_keeps_chunks_from_before_paths_were_recorded(self):
        # A base built before paths were recorded must not lose its older
        # sources the first time a search syncs after one new `kb add`.
        self._run("add", "k", "notes")
        con = sqlite3.connect(core.DB_PATH)
        con.execute("INSERT INTO chunks VALUES ('k','legacy.md',0,'x',?)",
                    (core._pack([1.0, 0.0, 0.5]),))
        con.commit()
        con.close()
        out, _ = self._run("sync", "k")
        self.assertIn("0 removed", out)
        self.assertIn("legacy.md", self._sources())

    def test_legacy_dot_keys_are_replaced_not_duplicated(self):
        self._run("add", "k", "notes", "--exclude", "*.json")
        con = sqlite3.connect(core.DB_PATH)
        con.execute("DELETE FROM sources")          # as stored before this change
        con.execute("UPDATE chunks SET source='./' || source")
        con.commit()
        con.close()
        self._run("add", "k", "./notes", "--exclude", "*.json")
        self.assertEqual(self._sources(), ["notes/a.md", "notes/b.md"])

    def test_old_roots_layout_is_migrated(self):
        self._run("add", "k", "notes", "--exclude", "*.json")
        con = sqlite3.connect(core.DB_PATH)
        con.execute("DROP TABLE roots")
        con.execute("CREATE TABLE roots (kb TEXT, path TEXT, cwd TEXT, exclude TEXT, "
                    "PRIMARY KEY (kb, path))")
        con.execute("INSERT INTO roots VALUES ('k','notes',?,?)",
                    (os.getcwd(), json.dumps(["*.json"])))
        con.commit()
        con.close()
        out, code = self._run("sync", "k")
        self.assertIsNone(code)
        self.assertIn("0 removed", out)
        self.assertIn("2 unchanged", out)

    def test_dot_root_keys_match_between_add_and_sync(self):
        self._run("add", "k", "./notes", "--exclude", "*.json")
        self.assertEqual(self._sources(), ["notes/a.md", "notes/b.md"])
        out, _ = self._run("sync", "k")
        self.assertIn("0 files indexed", out)
        self.assertIn("0 removed", out)

    def test_same_relative_path_from_two_directories(self):
        other = os.path.join(self.tmp, "other")
        os.makedirs(os.path.join(other, "notes"))
        with open(os.path.join(other, "notes", "a.md"), "w") as f:
            f.write("# Other\nother text\n")
        self._run("add", "k", "notes", "--exclude", "*.json")
        os.chdir(other)
        self._run("add", "k", "notes")
        srcs = self._sources()
        self.assertIn("notes/a.md", srcs)
        self.assertIn(os.path.join(os.path.realpath(other), "notes", "a.md"), srcs)
        out, _ = self._run("sync", "k")
        self.assertIn("0 removed", out)
        self.assertIn("0 files indexed", out)

    def test_same_relative_path_twice_in_one_add(self):
        other = os.path.join(self.tmp, "other")
        os.makedirs(os.path.join(other, "notes"))
        with open(os.path.join(other, "notes", "a.md"), "w") as f:
            f.write("# Other\nother text\n")
        # one key from the cwd, one from an absolute root: still two files
        self._run("add", "k", "notes", os.path.join(other, "notes"))
        os.chdir(other)
        self._run("add", "k", "notes")
        con = sqlite3.connect(core.DB_PATH)
        n = con.execute("SELECT COUNT(DISTINCT path) FROM sources WHERE kb='k' "
                        "AND path LIKE '%a.md'").fetchone()[0]
        con.close()
        self.assertEqual(n, 2)

    def test_emptied_root_removes_nothing(self):
        self._run("add", "k", "notes")
        for name in ("a.md", "b.md"):
            os.remove(os.path.join(self.root, "notes", name))
        os.remove(os.path.join(self.root, "notes", "data", "rows.json"))
        out, _ = self._run("sync", "k")
        self.assertIn("0 removed", out)
        self.assertEqual(len(self._sources()), 3)

    def test_search_indexes_newest_of_a_large_backlog(self):
        self._run("add", "k", "notes")
        for i in range(core.AUTOSYNC_MAX_FILES + 1):
            self._write("notes/n%02d.md" % i, "# N\nnote %d\n" % i)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self._run("search", "k", "note")
        self.assertIn("kb sync k", err.getvalue())
        srcs = self._sources()
        self.assertEqual(len(srcs), 3 + core.AUTOSYNC_MAX_FILES)
        missing = [("notes/n%02d.md" % i) for i in range(core.AUTOSYNC_MAX_FILES + 1)
                   if "notes/n%02d.md" % i not in srcs]
        self.assertEqual(len(missing), 1)
        out, _ = self._run("sync", "k")          # the rest arrives with a sync
        self.assertIn("1 files indexed", out)

    def test_sync_without_recorded_paths_says_what_to_do(self):
        out, code = self._run("sync", "nobase")
        self.assertIn("kb add", str(code))

    def test_rm_forgets_paths(self):
        self._run("add", "k", "notes")
        self._run("rm", "k")
        _out, code = self._run("sync", "k")
        self.assertIn("no recorded paths", str(code))

    def test_search_syncs_first_so_new_notes_are_found(self):
        self._run("add", "k", "notes")
        self._write("notes/new.md", "# N\nfreshly written NEWMARK\n")
        out, _ = self._run("search", "k", "NEWMARK", "--full")
        self.assertIn("notes/new.md", out)

    def test_autosync_can_be_turned_off(self):
        self._run("add", "k", "notes")
        self._write("notes/new.md", "# N\nNEWMARK\n")
        os.environ["FXLLA_KB_AUTOSYNC"] = "0"
        self.addCleanup(os.environ.pop, "FXLLA_KB_AUTOSYNC", None)
        out, _ = self._run("search", "k", "NEWMARK")
        self.assertNotIn("notes/new.md", out)

    def test_missing_root_removes_nothing(self):
        # An unmounted disk must not read as every file deleted.
        self._run("add", "k", "notes")
        moved = self.root + "-away"
        os.rename(self.root, moved)
        self.addCleanup(lambda: os.path.exists(moved) and os.rename(moved, self.root))
        os.chdir(self.tmp)
        out, _ = self._run("sync", "k")
        self.assertIn("0 removed", out)
        self.assertEqual(len(self._sources()), 3)

    def test_full_prints_whole_chunk(self):
        self._write("notes/long.md", "# L\n" + "word " * 100 + "TAILMARK\n")
        self._run("add", "k", "notes")
        short, _ = self._run("search", "k", "TAILMARK")
        full, _ = self._run("search", "k", "TAILMARK", "--full")
        self.assertNotIn("TAILMARK", short)    # the preview stops at 200 characters
        self.assertIn("TAILMARK", full)


class TestExactNames(unittest.TestCase):
    def test_identifiers(self):
        self.assertEqual(core._identifiers("what does FUN_1443c50a0 do at 0x1940"),
                         ["FUN_1443c50a0", "0x1940"])
        self.assertEqual(core._identifiers("TITLE lock wait per frame views RwLock"),
                         ["RwLock"])
        self.assertEqual(core._identifiers("world start dip in every run three fps"), [])
        self.assertEqual(core._identifiers("frame f1834 and VICTORY_MEM_DIRECT"),
                         ["f1834", "VICTORY_MEM_DIRECT"])
        # words that only look like names are left to similarity search
        self.assertEqual(core._identifiers("x86 mp4 MP3 h264 fps60 N+2 3.42 e.g 2026-12-05"), [])
        self.assertEqual(core._identifiers("where is __init__ called"), ["__init__"])
        self.assertEqual(core._identifiers("bytes read at host.rs:4166 by PS_DeferredPedTexturedNC"),
                         ["host.rs:4166", "PS_DeferredPedTexturedNC"])
        self.assertTrue(core._has_name("see host.rs:4166-4169 there", "host.rs:4166"))
        self.assertFalse(core._has_name("see host.rs:41660", "host.rs:4166"))

    def test_hex_name_matches_whole_names_only(self):
        self.assertTrue(core._has_name("at 0x1940 here", "0x1940"))
        self.assertFalse(core._has_name("at 0x19400 here", "0x1940"))
        self.assertFalse(core._has_name("af1834", "f1834"))

    def test_chunk_with_the_exact_name_ranks_first(self):
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE chunks (kb TEXT, source TEXT, idx INTEGER, "
                    "text TEXT, emb BLOB)")
        rows = [("near.md", "about water readback rings", [1.0, 0.0]),
                ("exact.md", "FUN_1443c50a0 submits the batch", [0.0, 1.0])]
        for i, (src, text, vec) in enumerate(rows):
            con.execute("INSERT INTO chunks VALUES ('k',?,?,?,?)",
                        (src, i, text, core._pack(vec)))
        qv = [1.0, 0.0]          # similarity prefers near.md
        plain = core._search(con, "k", "water readback", qv, 1, None)
        named = core._search(con, "k", "fun_1443c50a0 water", qv, 1, None)
        self.assertEqual(plain[0][1], "near.md")
        self.assertEqual(named[0][1], "exact.md")   # found by SQL, case-insensitive


class TestKbEvents(unittest.TestCase):
    QUERY = "zebra-unique-query-text"

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.state = os.path.join(self.tmp, "state")
        self.saved = (core.KB_DIR, core.DB_PATH, core.Embedder,
                      os.environ.get("FXLLA_STATE_DIR"),
                      os.environ.pop("FXLLA_CALLER", None))
        core.KB_DIR = os.path.join(self.tmp, "kb")
        core.DB_PATH = os.path.join(core.KB_DIR, "kb.db")
        core.Embedder = _FakeEmbedder
        os.environ["FXLLA_STATE_DIR"] = self.state
        self.doc = os.path.join(self.tmp, "notes.txt")
        with open(self.doc, "w") as f:
            f.write("alpha beta gamma " * 20)

    def tearDown(self):
        core.KB_DIR, core.DB_PATH, core.Embedder = self.saved[:3]
        for key, val in (("FXLLA_STATE_DIR", self.saved[3]),
                         ("FXLLA_CALLER", self.saved[4])):
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    def _main(self, *argv):
        out = io.StringIO()
        saved = sys.argv
        sys.argv = ["core.py"] + list(argv)
        code = None
        try:
            with contextlib.redirect_stdout(out):
                try:
                    core.main()
                except SystemExit as e:
                    code = e.code
        finally:
            sys.argv = saved
        return out.getvalue(), code

    def _events(self):
        path = os.path.join(self.state, "kb.jsonl")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def test_add_search_rm_each_write_one_record(self):
        self._main("add", "k1", self.doc)
        self._main("search", "k1", self.QUERY, "--json")
        self._main("rm", "k1")
        add, search, rm = self._events()
        self.assertEqual((add["kind"], add["kb"], add["source"], add["ok"]),
                         ("add", "k1", "notes.txt", True))
        self.assertGreater(add["chunks_added"], 0)
        self.assertEqual((search["kind"], search["kb"], search["ok"]),
                         ("search", "k1", True))
        self.assertGreater(search["hits"], 0)
        self.assertIsNotNone(search["top_score"])
        self.assertFalse(search["embed_cold"])
        self.assertIsNone(search["error"])
        self.assertEqual((rm["kind"], rm["kb"], rm["source"], rm["ok"]),
                         ("rm", "k1", None, True))
        for rec in (add, search, rm):
            self.assertIsInstance(rec["duration_ms"], int)
            self.assertEqual(rec["caller"], "cli")
            self.assertIn("ts", rec)

    def test_add_of_dot_logs_the_resolved_name(self):
        cwd = os.getcwd()
        os.chdir(os.path.dirname(self.doc))
        try:
            self._main("add", "k1", ".")
        finally:
            os.chdir(cwd)
        self.assertEqual(self._events()[-1]["source"],
                         os.path.basename(os.path.realpath(self.tmp)))

    def test_embed_cold_reflects_a_server_this_process_started(self):
        self._main("add", "k1", self.doc)
        core.Embedder = _FakeColdEmbedder
        self._main("search", "k1", self.QUERY, "--json")
        self.assertTrue(self._events()[-1]["embed_cold"])

    def test_embedder_started_is_false_until_it_spawns_a_server(self):
        self.assertIs(self.saved[2].started, False)

    def test_failure_is_recorded_and_exit_code_kept(self):
        _out, code = self._main("search", "empty", self.QUERY, "--json")
        self.assertIn("empty", str(code))
        rec = self._events()[-1]
        self.assertFalse(rec["ok"])
        self.assertEqual((rec["kind"], rec["hits"]), ("search", 0))
        self.assertIsNone(rec["top_score"])
        self.assertTrue(rec["error"].startswith("knowledge base"))
        self.assertLessEqual(len(rec["error"]), 200)

    def test_error_is_first_line_capped_and_home_free(self):
        home = os.path.expanduser("~")
        saved = core.cmd_rm

        def boom(_a):
            sys.exit("first %s/x\n" % home + "second line" + "y" * 400)
        core.cmd_rm = boom
        try:
            self._main("rm", "k1")
        finally:
            core.cmd_rm = saved
        err = self._events()[-1]["error"]
        self.assertNotIn("second", err)
        self.assertNotIn(home, err)
        self.assertLessEqual(len(err), 200)

    def test_no_query_text_in_the_log(self):
        self._main("add", "k1", self.doc)
        self._main("search", "k1", self.QUERY, "--json")
        self._main("search", "nokb", self.QUERY)
        with open(os.path.join(self.state, "kb.jsonl")) as f:
            raw = f.read()
        self.assertNotIn(self.QUERY, raw)
        self.assertNotIn("alpha beta", raw)
        self.assertNotIn(self.tmp, raw)

    def test_search_embeds_the_query_through_embed_query(self):
        # embed_query is what adds the model's query instruction; a search
        # that called embed() directly would silently lose it.
        self._main("add", "k1", self.doc)
        _FakeEmbedder.queries = []
        self._main("search", "k1", self.QUERY)
        self.assertEqual(_FakeEmbedder.queries, [self.QUERY])

    def test_printed_output_is_unchanged_by_telemetry(self):
        self._main("add", "k1", self.doc)
        on, code_on = self._main("search", "k1", self.QUERY, "--json")
        # A state dir that is a regular file makes every append fail.
        blocker = os.path.join(self.tmp, "blocker")
        open(blocker, "w").close()
        os.environ["FXLLA_STATE_DIR"] = blocker
        off, code_off = self._main("search", "k1", self.QUERY, "--json")
        self.assertEqual(on, off)
        self.assertEqual(code_on, code_off)
        self.assertTrue(json.loads(on))

    def test_mcp_search_is_attributed_to_mcp(self):
        # Real subprocess path: an empty base exits before any embedder starts.
        env = dict(os.environ, FXLLA_STORE=self.tmp)
        env.pop("FXLLA_CALLER", None)
        req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": "rag_search",
                                     "arguments": {"kb": "none", "query": "q"}}})
        proc = subprocess.run(
            [sys.executable, os.path.join(os.path.dirname(core.__file__), "rag_mcp.py")],
            input=req + "\n", capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("error:", proc.stdout)
        self.assertEqual(self._events()[-1]["caller"], "mcp")


class TestMCP(unittest.TestCase):
    def test_initialize(self):
        r = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(r["result"]["serverInfo"]["name"], "fxlla-rag")

    def test_tools_list(self):
        r = mcp_server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual([t["name"] for t in r["result"]["tools"]], ["rag_search"])

    def test_notification_no_response(self):
        self.assertIsNone(mcp_server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))


if __name__ == "__main__":
    unittest.main()
