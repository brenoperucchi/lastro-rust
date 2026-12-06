#!/usr/bin/env python3
"""R3AB resident experts (LASTRO_R3): the SIMPLE analyzer of the A/B window (adapted from the G16 S3 fusion one; only the decision rule and the path evidence change). Criterion: CRITERIO.md (frozen before any request).

Reads `<prefix>.requests.tsv` (one row per request) and `<dir>/validade-r3ab.txt` (written by the window script) and prints ONE decision:
ADOTAVEL, NENHUM or SEM PROVA. Fail CLOSED: a missing, unreadable or inconsistent table, a failed validity condition or any unexpected error is SEM PROVA.
No zones, no floors: per prompt a paired mean, a fixed t interval and a gain in % of the step; all comparisons are exact (Fractions).

Usage: analisa-r3ab.py <dir-with-r3ab.requests.tsv-and-validade-r3ab.txt> | analisa-r3ab.py autoteste
Exit code: 0 for ADOTAVEL or NENHUM; 3 for SEM PROVA; 2 for a usage error.
"""
import hashlib
import os
import re
import sys
from fractions import Fraction

# ---- constants frozen in CRITERIO.md (the autotest checks each literal against the criterion text) ----
CASES = ("p2", "p4")
STEPS = 64                 # decode steps per request
WARMUP_PER_ARM = 2         # discarded requests per arm and prompt
BLOCKS = 3                 # palindromic blocks A B B A per prompt
PAIRS = 2 * BLOCKS         # 6 adjacent pairs per prompt
NCAM = 40                  # MoE layers: B takes the resident path in every layer of every token
T95_DF5 = Fraction(25706, 10000)   # t of Student, 95% two sided, 5 degrees of freedom
GAIN_ADOPT = Fraction(1)           # % of the step
NOISE_MAX = Fraction(1)            # % of the step (sample standard deviation of the 6 A medians / their mean)
COLUMNS = ["request", "case", "arm", "discarded", "steps", "ms_median", "out_hash", "r3_calls"]


def expected_script():
    """The frozen script: per prompt `ref` (discarded), `A A B B` (discarded) and 3 blocks `A B B A` (measured): (case, arm, discarded)."""
    s = []
    for c in CASES:
        s.append((c, "ref", 1))
        s += [(c, "A", 1)] * WARMUP_PER_ARM + [(c, "B", 1)] * WARMUP_PER_ARM
        for _ in range(BLOCKS):
            s += [(c, "A", 0), (c, "B", 0), (c, "B", 0), (c, "A", 0)]
    return s


RUN_ID_RE = r"[0-9]{8}-[0-9]{6}-[0-9a-f]{16}"   # the run id the launcher generates (stamp + 64 random bits) and the window writes in the validity


class NoProof(Exception):
    """SEM PROVA: the reason is the message."""


class StopUnit(Exception):
    """The safety stage of the window failed or did not finish: an infrastructure or implementation failure that STOPS the unit (reported to the exec, CRITERIO.md 6). It is NOT a decision: exit 4, no `DECISAO:` line."""


def check_safety(validity):
    if validity.get("seguranca") != "OK":
        raise StopUnit(f"the safety stage is {validity.get('seguranca')!r} (OK expected): no A/B request counts, nothing is decided")


def parse_ms(text):
    """A decimal text (digits, one dot) to an exact Fraction; anything else (NaN, inf, sign, exponent, empty) is refused."""
    parts = text.split(".")
    if not (1 <= len(parts) <= 2) or any(not p.isdigit() or not p.isascii() for p in parts) or (len(parts) == 2 and parts[1] == ""):
        raise NoProof(f"ms_median is not a plain decimal number: {text!r}")
    v = Fraction(parts[0]) + (Fraction(parts[1]) / Fraction(10) ** len(parts[1]) if len(parts) == 2 else 0)
    if v <= 0:
        raise NoProof(f"ms_median is not positive: {text!r}")
    return v


def read_table(path):
    try:
        with open(path, "rb") as f:
            raw = f.read()   # review 325: ONE read; the hash and the parse come from the same bytes
        lines = raw.decode("utf-8").split("\n")
    except (OSError, UnicodeDecodeError) as e:
        raise NoProof(f"requests table unreadable ({e.__class__.__name__})")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines or lines[0].split("\t") != COLUMNS:
        raise NoProof("requests table without the expected header")
    rows = []
    for ln in lines[1:]:
        cells = ln.split("\t")
        if len(cells) != len(COLUMNS):
            raise NoProof(f"requests table row with {len(cells)} cells (expected {len(COLUMNS)})")
        rows.append(dict(zip(COLUMNS, cells)))
    return rows, hashlib.sha256(raw).hexdigest()


def read_validity(path):
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read().split("\n")
    except (OSError, UnicodeDecodeError) as e:   # review 316: an undecodable validity has no readable structure: the same class as a missing one
        raise StopUnit(f"validity missing or incomplete (file unreadable: {e.__class__.__name__}): the window left no complete validity file, so nothing can be decided; a copy or infrastructure failure STOPS the unit")
    if text and text[-1] == "":   # ONE final line break (and nothing else) may follow the end marker, as in the launcher (`tail -n 1`)
        text.pop()
    if not text or text[0] != "R3AB-VALIDADE v1" or text[-1] != "FIM-VALIDADE" or text.count("FIM-VALIDADE") != 1:
        raise StopUnit("validity missing or incomplete (no header, no end marker, or the end marker is not the last content line): the window left no complete validity file, so nothing can be decided; a copy or infrastructure failure STOPS the unit")
    d = {}
    for ln in text[1:-1]:   # only between the header and the end marker
        if "=" in ln:
            k, v = ln.split("=", 1)
            if k in d:
                raise NoProof(f"validity file repeats {k}")
            d[k] = v
    return d


def read_voucher(path):
    """The preflight voucher (`.preflight-ok`, written by the preflight BEFORE the window): header R3AB-PREFLIGHT v1, key=value lines, end marker."""
    try:
        with open(path, "rb") as f:
            raw = f.read()   # review 319: ONE read; the hash and the parse come from the same bytes
        text = raw.decode("utf-8").split("\n")
    except UnicodeDecodeError as e:   # review 316: a voucher that is PRESENT but not decodable is malformed (integrity: SEM PROVA, after the envelope rc and the table)
        raise NoProof(f"preflight voucher present but not decodable ({e.__class__.__name__})")
    except OSError as e:
        raise StopUnit(f"preflight voucher missing (file unreadable: {e.__class__.__name__}): the copy brought no voucher, so nothing can be decided; a copy or infrastructure failure STOPS the unit (a voucher that is present but malformed or different is integrity: SEM PROVA)")
    if text and text[-1] == "":   # ONE final line break only (as the validity and the launcher)
        text.pop()
    if not text or text[0] != "R3AB-PREFLIGHT v1" or text[-1] != "FIM-PREFLIGHT" or text.count("FIM-PREFLIGHT") != 1:
        raise NoProof("preflight voucher without its header, or its end marker is missing, repeated or not the last content line")
    d = {}
    for ln in text[1:-1]:   # only between the header and the end marker
        if "=" in ln:
            k, v = ln.split("=", 1)
            if k in d:
                raise NoProof(f"preflight voucher repeats {k}")
            d[k] = v
    d["_bytes_sha256"] = hashlib.sha256(raw).hexdigest()
    return d


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_rows(rows):
    """The table is the frozen script, in order, with exact fields; returns (ms by (case, arm) for the measured requests in order)."""
    script = expected_script()
    if len(rows) != len(script):
        raise NoProof(f"the table has {len(rows)} requests (expected {len(script)})")
    ref_hash = {}
    b_calls = {}
    ms = {(c, a): [] for c in CASES for a in ("A", "B")}
    for k, (row, (case, arm, disc)) in enumerate(zip(rows, script), 1):
        if row["request"] != str(k) or row["case"] != case or row["arm"] != arm or row["discarded"] != str(disc):
            raise NoProof(f"request {k} is not {case} {arm} discarded={disc} of the script")
        if row["steps"] != str(STEPS):
            raise NoProof(f"request {k}: steps {row['steps']} (expected {STEPS})")
        h = row["out_hash"]
        if len(h) != 16 or any(ch not in "0123456789abcdef" for ch in h):
            raise NoProof(f"request {k}: out_hash is not 16 lower-case hex digits")
        fl = row["r3_calls"]
        if not fl.isdigit() or not fl.isascii():
            raise NoProof(f"request {k}: r3_calls is not a number")
        if arm == "ref":
            ref_hash[case] = h
        elif h != ref_hash.get(case):
            raise NoProof(f"request {k} ({case} {arm}): the output is not bit for bit equal to the ref")
        if arm == "B":
            if int(fl) < STEPS * NCAM or int(fl) % NCAM != 0:
                raise NoProof(f"request {k} ({case} B): {fl} resident MoE steps (expected a multiple of {NCAM}, at least {STEPS * NCAM})")
            if case not in b_calls:
                b_calls[case] = int(fl)
            elif int(fl) != b_calls[case]:
                raise NoProof(f"request {k} ({case} B): {fl} resident MoE steps, but {b_calls[case]} in the first B request of the case")
        elif int(fl) != 0:
            raise NoProof(f"request {k} ({case} {arm}): {fl} resident MoE steps (expected 0)")
        m = parse_ms(row["ms_median"])
        if not disc:
            ms[(case, arm)].append(m)
    return ms


def per_prompt(a, b):
    """a, b: the 6 measured medians of A and B in occurrence order; pair i is (a[i], b[i]). Returns (gain %, ci_excludes_zero, noise %) as Fractions/bool."""
    if len(a) != PAIRS or len(b) != PAIRS:
        raise NoProof("a prompt does not have 6 measured requests per arm")
    d = [bb - aa for aa, bb in zip(a, b)]
    s_a = sum(a) / PAIRS
    mean_d = sum(d) / PAIRS
    var_d = sum((x - mean_d) ** 2 for x in d) / (PAIRS - 1)
    var_a = sum((x - s_a) ** 2 for x in a) / (PAIRS - 1)
    gain = -mean_d / s_a * 100
    # the upper end of the 95% interval of the paired mean is below zero: mean + t sqrt(var/6) < 0  <=>  mean < 0 and t^2 var / 6 < mean^2
    excludes = mean_d < 0 and T95_DF5 ** 2 * var_d / PAIRS < mean_d ** 2
    # noise: sample sd of the A medians over their mean, in %: sd/mean <= 1%  <=>  var <= (mean/100)^2 x (NOISE_MAX)^2
    noisy = var_a * 10000 > s_a ** 2 * NOISE_MAX ** 2
    return gain, excludes, noisy


def decide(rows, validity, crit_sha, analyzer_sha, table_sha, voucher):
    """Returns (decision text, lines); raises NoProof for every validity failure."""
    lines = []
    check_safety(validity)
    if validity.get("estado") != "VALIDA" or validity.get("rc") != "0":
        raise NoProof(f"validity: estado={validity.get('estado')!r} rc={validity.get('rc')!r} (VALIDA and 0 expected)")
    if validity.get("veredito") != "VALIDO":
        raise NoProof(f"validity: seguranca={validity.get('seguranca')!r} veredito={validity.get('veredito')!r} (OK and VALIDO expected)")
    # the two executables of the window are the ones the preflight (outside the window) recorded: the voucher is a separate file, written before the first request
    for k in ("bin_integra_sha256", "bin_encadeia_sha256"):
        want = voucher.get(k, "")
        if len(want) != 64 or any(ch not in "0123456789abcdef" for ch in want):
            raise NoProof(f"preflight voucher: {k} is not a sha256")
        if validity.get(k) != want:
            raise NoProof(f"validity: {k} is not the one of the preflight voucher")
    # review 317 (P2): the voucher must be COMPLETE (the six keys the window writes) and the script the preflight recorded must be the one the window ran
    for k in ("script_sha256", "gguf_identity_sha256", "gguf_sha256"):
        got = voucher.get(k, "")
        if len(got) != 64 or any(ch not in "0123456789abcdef" for ch in got):
            raise NoProof(f"preflight voucher: {k} is not a sha256")
    if validity.get("origin_script_sha256") != voucher["script_sha256"]:
        raise NoProof("validity: the script is not the one of the preflight voucher")
    # review 318 (P2): the collected voucher is, byte for byte, the one the window checked before the first request (covers the two GGUF hashes)
    if validity.get("preflight_sha256") != voucher.get("_bytes_sha256"):
        raise NoProof("validity: the collected preflight voucher is not the one the window checked (preflight_sha256)")
    if voucher.get("criterio_sha256") != crit_sha:
        raise NoProof("preflight voucher: the criterion is not the one of the preflight")
    if validity.get("origin_criterio_sha256") != crit_sha or validity.get("origin_analisador_sha256") != analyzer_sha:
        raise NoProof("validity: the criterion or the analyzer is not the version captured before the first request")
    if validity.get("requests_sha256") != table_sha:
        raise NoProof("validity: the table is not the one the window wrote")
    ms = check_rows(rows)
    res = {}
    for c in CASES:
        gain, excludes, noisy = per_prompt(ms[(c, "A")], ms[(c, "B")])
        res[c] = (gain, excludes, noisy)
        lines.append(f"  {c}: gain {float(gain):+.3f}% of the step, 95% interval {'excludes zero in favor of B' if excludes else 'does not exclude zero in favor of B'}, noise of A {'ABOVE' if noisy else 'within'} {NOISE_MAX}%")
    if any(noisy for _, _, noisy in res.values()):
        raise NoProof("the noise of A is above the fixed limit in at least one prompt")
    gains = [g for g, _, _ in res.values()]
    if all(g >= GAIN_ADOPT for g in gains) and all(e for _, e, _ in res.values()):
        return "ADOTAVEL (gain at least 1.0% in both prompts, interval excluding zero in both, output bit for bit equal)", lines
    return "NENHUM (gain under 1.0% in at least one prompt or a 95% interval that does not exclude zero: stop and report the number, no new instrumentation round)", lines


def envelope_class(envelope_rc, validity=None, run_id=None):
    """Review 315: the envelope rc, AFTER a complete validity with the safety OK. 0 or None: goes on; 5 or 6: the service restore failed AFTER the command (rc 0), the decision stands (returns the ATENCAO line); 4, 124, 130, 137, 143: the window did not finish cleanly, SEM PROVA; anything else (255 of the ssh, 2, 3, unknown): the unit STOPS (check the remote, collect again)."""
    if run_id is not None and (validity is None or validity.get("execucao") != run_id):   # review 325: with the launcher's run id, a validity from another run never decides, whatever the envelope rc
        raise StopUnit(f"the validity is not from this run (execucao={validity.get('execucao') if validity is not None else None}, expected {run_id}): collect again")
    if envelope_rc in (None, 0):
        return None
    if envelope_rc == 3 and validity is not None and validity.get("rc") == "3" and run_id is not None and validity.get("execucao") == run_id:   # rc 3 is AMBIGUOUS by design (the envelope exits 2/3 before the command, and the window itself exits 3 when it is SEM PROVA): it is the window's relay only if the validity PROVES it belongs to this run (it carries the run id the launcher generated and handed to the window) and says rc=3; then the validity decides. Any other rc 3 (validity without this run id, stale, rc=0) stops the unit
        return None
    if envelope_rc in (5, 6):   # review 316: the line is the service restore alert; it applies ONLY when the window itself ended with rc 0 (validity rc=0): the envelope puts 5 or 6 with the command in rc 0. A validity with ANOTHER rc (for instance the 6 of the window's own log sanitizing, which the envelope relays) is the window's failure, not a restore failure: no line
        return f"ATENCAO: envelope rc {envelope_rc} (restauracao do servico), decisao mantida" if validity is not None and validity.get("rc") == "0" else None
    if envelope_rc in (4, 124, 130, 137, 143):
        raise NoProof(f"the envelope ended with rc {envelope_rc} after the safety stage (complete validity, safety OK): the window did not finish cleanly")
    raise StopUnit(f"envelope rc {envelope_rc} unexpected (check remote, collect again)")


def run(directory, envelope_rc=None, run_id=None):
    attention = None
    try:
        table = os.path.join(directory, "r3ab.requests.tsv")
        validity = read_validity(os.path.join(directory, "validade-r3ab.txt"))
        check_safety(validity)   # BEFORE the table: a window that stopped in the safety stage has no table, and that is not a decision
        # review 315, fixed precedence after a complete validity with the safety OK: 1) voucher MISSING = the unit stops (broken copy: it prevails over everything, even a timeout or a missing table); 2) the envelope rc; 3) unreadable table = SEM PROVA; 4) the statistics (a voucher present but malformed is SEM PROVA, raised after 2 and 3)
        voucher_err = None
        voucher = None
        try:
            voucher = read_voucher(os.path.join(directory, ".preflight-ok"))
        except NoProof as e:
            voucher_err = e
        attention = envelope_class(envelope_rc, validity, run_id)
        rows, table_sha = read_table(table)
        if voucher_err is not None:
            raise voucher_err
        here = os.path.dirname(os.path.abspath(__file__))
        text, lines = decide(rows, validity, sha256_file(os.path.join(here, "CRITERIO.md")), sha256_file(os.path.abspath(__file__)), table_sha, voucher)
    except StopUnit as e:
        print(f"STOPS THE UNIT (report to exec): {e}")
        return 4
    except NoProof as e:
        if attention:   # review 316: the restore alert also goes with a SEM PROVA decided AFTER the envelope rc (noise, B != ref, unreadable table, malformed voucher)
            print(attention)
        print(f"DECISAO: SEM PROVA ({e})")
        return 3
    except Exception as e:   # fail closed: nothing unexpected becomes a decision
        if attention:
            print(attention)
        print(f"DECISAO: SEM PROVA (internal analyzer error: {e.__class__.__name__}: {e})")
        return 3
    if attention:
        print(attention)
    for ln in lines:
        print(ln)
    print(f"DECISAO: {text}")
    return 0


# --------------------------------------------------------------------------------------------------------------------------------
# autotest

def fmt(x):
    return f"{float(x):.6f}"

def build(a_ms=None, b_ms=None, tweak=None):
    script = expected_script()
    """Rows of a full window: A medians `a_ms[case]` (6), B medians `b_ms[case]` (6), in occurrence order; `tweak(k, row)` edits row k (1-based)."""
    a_ms = a_ms or {c: [Fraction(10)] * 6 for c in CASES}
    b_ms = b_ms or {c: [Fraction(10)] * 6 for c in CASES}
    rows, seen = [], {(c, a): 0 for c in CASES for a in ("A", "B")}
    for k, (c, arm, disc) in enumerate(script, 1):
        if disc:
            m = Fraction(10)
        else:
            m = (a_ms if arm == "A" else b_ms)[c][seen[(c, arm)]]
            seen[(c, arm)] += 1
        row = {"request": str(k), "case": c, "arm": arm, "discarded": str(disc), "steps": "64", "ms_median": fmt(m), "out_hash": "0123456789abcdef" if c == "p2" else "fedcba9876543210", "r3_calls": "2960" if arm == "B" else "0"}
        if tweak:
            tweak(k, row)
        rows.append(row)
    return rows

def gain_case(g):
    """B = A x (1 - g/100) in every pair, A = 10: exact gain g (a Fraction in %)."""
    return {c: [Fraction(10) * (1 - Fraction(g) / 100)] * 6 for c in CASES}


def write_fixture(directory, gain, run_id=None):
    """A complete, coherent window result in `directory` (the 34-request table with a `gain` % gain, a complete validity with the safety OK, the preflight voucher), with the real hashes of this criterion and this analyzer."""
    here = os.path.dirname(os.path.abspath(__file__))
    names = ("r3ab.requests.tsv", "validade-r3ab.txt", ".preflight-ok")
    if any(os.path.lexists(os.path.join(directory, n)) for n in names):   # review 315: NEVER overwrite a real window result; checked before the first write, and the files are created in exclusive mode
        raise SystemExit(f"fixture refused: {directory} already holds one of {', '.join(names)}")
    rows = build(b_ms=gain_case(gain))
    table = os.path.join(directory, "r3ab.requests.tsv")
    with open(table, "x", encoding="utf-8") as f:
        f.write("\t".join(COLUMNS) + "\n" + "".join("\t".join(r[c] for c in COLUMNS) + "\n" for r in rows))
    bi, be, sc = "1" * 64, "2" * 64, "4" * 64
    crit = sha256_file(os.path.join(here, "CRITERIO.md"))
    voucher_text = "R3AB-PREFLIGHT v1\n" + "".join(f"{k}={x}\n" for k, x in {"criterio_sha256": crit, "script_sha256": sc, "bin_integra_sha256": bi, "bin_encadeia_sha256": be, "gguf_identity_sha256": "5" * 64, "gguf_sha256": "6" * 64}.items()) + "FIM-PREFLIGHT\n"
    v = {"estado": "VALIDA", "rc": "0", "seguranca": "OK", "veredito": "VALIDO", "bin_integra_sha256": bi, "bin_encadeia_sha256": be, "origin_criterio_sha256": crit, "origin_analisador_sha256": sha256_file(os.path.abspath(__file__)), "origin_script_sha256": sc, "preflight_sha256": hashlib.sha256(voucher_text.encode()).hexdigest(), "requests_sha256": sha256_file(table)}
    if run_id is not None:
        v["execucao"] = run_id
    with open(os.path.join(directory, "validade-r3ab.txt"), "x", encoding="utf-8") as f:
        f.write("R3AB-VALIDADE v1\n" + "".join(f"{k}={x}\n" for k, x in v.items()) + "FIM-VALIDADE\n")
    with open(os.path.join(directory, ".preflight-ok"), "x", encoding="utf-8") as f:
        f.write(voucher_text)


def autoteste():
    import re
    import tempfile
    here = os.path.dirname(os.path.abspath(__file__))
    crit = open(os.path.join(here, "CRITERIO.md"), encoding="utf-8").read()
    # the constants are the criterion's (each literal appears in the criterion text)
    for lit in ("2,5706", "1,0%", "NCAM · (n + 64)", "múltiplo de 40", "6 pares", "34 pedidos", "`A B B A`"):
        assert lit in crit, lit
    assert (STEPS, WARMUP_PER_ARM, BLOCKS, PAIRS, NCAM) == (64, 2, 3, 6, 40)
    assert (T95_DF5, GAIN_ADOPT, NOISE_MAX) == (Fraction(25706, 10000), 1, 1)
    script = expected_script()
    assert len(script) == 34 and script[0] == ("p2", "ref", 1) and script[17] == ("p4", "ref", 1)
    assert [x[1] for x in script[1:17]] == ["A", "A", "B", "B"] + ["A", "B", "B", "A"] * 3 and sum(1 for x in script if x[2] == 0) == 24

    BI, BE = "1" * 64, "2" * 64
    SC, GI, GS = "4" * 64, "5" * 64, "6" * 64
    good_v = {"estado": "VALIDA", "rc": "0", "seguranca": "OK", "veredito": "VALIDO", "bin_integra_sha256": BI, "bin_encadeia_sha256": BE, "origin_criterio_sha256": "C", "origin_analisador_sha256": "N", "origin_script_sha256": SC, "preflight_sha256": "8" * 64, "requests_sha256": "T"}
    good_voucher = {"criterio_sha256": "C", "script_sha256": SC, "bin_integra_sha256": BI, "bin_encadeia_sha256": BE, "gguf_identity_sha256": GI, "gguf_sha256": GS, "_bytes_sha256": "8" * 64}

    def dec(rows, validity=None, voucher=None):
        v = dict(good_v if validity is None else validity)
        try:
            return decide(rows, v, "C", "N", "T", dict(good_voucher if voucher is None else voucher))
        except NoProof as e:
            return ("SEM PROVA", str(e))
        except StopUnit as e:
            return ("STOP", str(e))

    # ---- the boundaries of the gain: exactly 1.0% adopts, 0.999% does not (no intermediate band) ----
    assert dec(build(b_ms=gain_case(1)))[0].startswith("ADOTAVEL")
    assert dec(build(b_ms=gain_case(Fraction(999, 1000))))[0].startswith("NENHUM")   # 0.999% in both: under the floor
    assert dec(build(b_ms=gain_case(Fraction(1, 2))))[0].startswith("NENHUM")
    assert dec(build(b_ms=gain_case(3)))[0].startswith("ADOTAVEL")
    # B slower than A is NENHUM
    assert dec(build(b_ms=gain_case(-2)))[0].startswith("NENHUM")
    # one prompt at 1.0% and the other at 0.8%: not both at 1.0%: NENHUM
    mixed = gain_case(1)
    mixed["p4"] = gain_case(Fraction(8, 10))["p4"]
    assert dec(build(b_ms=mixed))[0].startswith("NENHUM")
    # one prompt at 2% and the other at 0.4%: NENHUM
    low = gain_case(2)
    low["p4"] = gain_case(Fraction(4, 10))["p4"]
    assert dec(build(b_ms=low))[0].startswith("NENHUM")
    # ---- the interval touching zero: a 2% mean gain with a wide spread of the pairs (A constant, B varying) includes zero ----
    wide = gain_case(2)
    wide["p2"] = [Fraction(10)] * 6
    wide["p2"] = [Fraction("9.0"), Fraction("9.0"), Fraction("9.0"), Fraction("9.0"), Fraction("10.0"), Fraction("10.2")]   # mean d = -0.633 (6.3% gain) but...
    r_wide = dec(build(b_ms=wide))
    # the interval: mean -0.6333, var of d = 0.2467 -> t sqrt(var/6) = 2.5706 x 0.2028 = 0.521 < 0.6333: excludes zero
    assert r_wide[0].startswith("ADOTAVEL"), r_wide
    wide["p2"] = [Fraction("9.0"), Fraction("9.0"), Fraction("10.0"), Fraction("10.0"), Fraction("10.0"), Fraction("10.5")]   # mean d = -0.4167 (4.2%), var 0.2417 -> half width 0.5159 > 0.4167
    r_wide = dec(build(b_ms=wide))
    assert r_wide[0].startswith("NENHUM") and "does not exclude zero in favor of B" in "\n".join(r_wide[1]), r_wide
    # exact interval boundary: pairs with mean d = -m and variance chosen so that t^2 var / 6 == m^2 is NOT excluded (strict), a hair under is
    ref_a = [Fraction(10)] * 6
    def pairs_b(ds):
        return [Fraction(10) + x for x in ds]
    # six differences: five equal to -x and one equal to -x + 6e: choose e so that the half width equals |mean| exactly is impossible with rationals (t is rational but sqrt is not): check both sides instead
    for ds, want in (([Fraction(-1, 10)] * 6, True), ([Fraction(-1, 10)] * 5 + [Fraction(1, 10)], False)):
        g, ex, _ = per_prompt(ref_a, pairs_b(ds))
        assert ex is want, (ds, g, ex)
    # ---- the noise of A: 1.0% passes (sd exactly 1% of the mean), above fails ----
    # A = 10 +- s with six values: sd = s sqrt(6/5)... use an exact one: values m -+ x in pairs (3 up, 3 down): variance = 6 x^2 / 5; sd/mean <= 1% <=> 6 x^2/5 <= (0.1)^2 <=> x <= 0.0912870929...
    def noisy_a(x):
        return {c: [Fraction(10) + x, Fraction(10) - x] * 3 for c in CASES}
    quiet = dec(build(a_ms=noisy_a(Fraction(9, 100)), b_ms={c: [Fraction("9.8")] * 6 for c in CASES}))
    assert quiet[0].startswith("ADOTAVEL") or quiet[0].startswith("NENHUM"), quiet   # 0.9% noise: valid
    loud = dec(build(a_ms=noisy_a(Fraction(10, 100)), b_ms={c: [Fraction("9.8")] * 6 for c in CASES}))
    assert loud[0] == "SEM PROVA" and "noise" in loud[1], loud
    loud_one = noisy_a(Fraction(9, 100))
    loud_one["p4"] = noisy_a(Fraction(10, 100))["p4"]
    assert dec(build(a_ms=loud_one, b_ms={c: [Fraction("9.8")] * 6 for c in CASES}))[0] == "SEM PROVA"   # one noisy prompt is enough
    # ---- the output must be bit for bit equal: any request (even a discarded one), any arm ----
    for k in (2, 6, 7, 19, 24, 34):
        r = dec(build(b_ms=gain_case(3), tweak=lambda kk, row, k=k: row.update(out_hash="0000000000000000") if kk == k else None))
        assert r[0] == "SEM PROVA" and "bit for bit" in r[1], (k, r)
    # ---- the path evidence ----
    for k in (4, 7):   # B rows (a discarded warm-up and a measured one) that are not a multiple of 40
        r = dec(build(b_ms=gain_case(3), tweak=lambda kk, row, k=k: row.update(r3_calls="2959") if kk == k else None))
        assert r[0] == "SEM PROVA" and "resident MoE steps" in r[1], (k, r)
    for k in (5, 7):   # B rows that are a multiple of 40 but below 40 x 64
        r = dec(build(b_ms=gain_case(3), tweak=lambda kk, row, k=k: row.update(r3_calls="2520") if kk == k else None))
        assert r[0] == "SEM PROVA" and "resident MoE steps" in r[1], (k, r)
    for bad in ("2520", "2961"):   # every B row of p2 with the same bad count: the consistency between B rows does not catch it, only the floor (2520) or the multiple check (2961)
        r = dec(build(b_ms=gain_case(3), tweak=lambda kk, row, bad=bad: row.update(r3_calls=bad) if row["arm"] == "B" and row["case"] == "p2" else None))
        assert r[0] == "SEM PROVA" and "expected a multiple of" in r[1], (bad, r)
    for k in (2, 6):   # A rows with resident MoE steps
        r = dec(build(b_ms=gain_case(3), tweak=lambda kk, row, k=k: row.update(r3_calls="2960") if kk == k else None))
        assert r[0] == "SEM PROVA" and "resident MoE steps" in r[1], (k, r)
    assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row.update(r3_calls="1") if kk == 1 else None))[0] == "SEM PROVA"      # ref with resident MoE steps
    assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row.update(r3_calls="x") if kk == 6 else None))[0] == "SEM PROVA"
    # one measured B of p2 with another value than the other B requests of the case
    assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row.update(r3_calls="3000") if kk == 7 else None))[0] == "SEM PROVA"
    # ---- the script ----
    assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row.update(arm="B") if kk == 2 else None))[0] == "SEM PROVA"
    assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row.update(discarded="0") if kk == 1 else None))[0] == "SEM PROVA"
    assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row.update(steps="63") if kk == 9 else None))[0] == "SEM PROVA"
    assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row.update(request="99") if kk == 9 else None))[0] == "SEM PROVA"
    assert dec(build(b_ms=gain_case(3))[:-1])[0] == "SEM PROVA"                                    # 33 requests
    assert dec(build(b_ms=gain_case(3)) + [build()[0]])[0] == "SEM PROVA"                           # 35 requests
    for bad in ("nan", "inf", "-1.0", "0", "0.0", "1e3", "", "1.", ".5", "1,5", " 1.0", "+1.0"):
        assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row, bad=bad: row.update(ms_median=bad) if kk == 9 else None))[0] == "SEM PROVA", bad
    assert dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row.update(out_hash="XYZ") if kk == 9 else None))[0] == "SEM PROVA"
    # ---- exact thresholds that the constants alone do not show ----
    def exact(a_ms, b_ms):
        """A and B medians per prompt as exact decimals (formatting them with 6 digits is exact for these values)."""
        return {c: [Fraction(x)] * 6 for c, x in zip(CASES, a_ms)}, {c: [Fraction(x)] * 6 for c, x in zip(CASES, b_ms)}
    a_, b_ = exact(("550", "550"), ("544.5", "544.5"))   # gain exactly 1.0% (5.5/550) in both
    assert dec(build(a_ms=a_, b_ms=b_))[0].startswith("ADOTAVEL"), "a gain exactly at the floor adopts"
    a_, b_ = exact(("550", "550"), ("544.6", "544.6"))   # 0.98%
    assert dec(build(a_ms=a_, b_ms=b_))[0].startswith("NENHUM"), "just under the floor"
    # BOTH prompts must reach the floor (not only the largest): 3% and 0.99%
    a_, b_ = exact(("100", "100"), ("97", "99.01"))
    assert dec(build(a_ms=a_, b_ms=b_))[0].startswith("NENHUM"), "the smallest gain decides: 0.99% in p4"
    # a mean gain with one pair far off: the sample variance (n - 1) keeps zero inside the interval, the population variance would not
    ds = [Fraction(-11, 50), Fraction(3, 50), Fraction(-13, 50), Fraction(-7, 50), Fraction(-23, 100), Fraction(1, 100)]
    g_, ex_, _ = per_prompt([Fraction(10)] * 6, [Fraction(10) + x for x in ds])
    assert not ex_ and g_ > 1, (g_, ex_)
    r_ = dec(build(b_ms={c: [Fraction(10) + x for x in ds] for c in CASES}))
    assert r_[0].startswith("NENHUM") and "does not exclude zero in favor of B" in "\n".join(r_[1]), r_
    # B slower than A: the interval does not exclude zero IN FAVOR OF B (the label says so)
    r_ = dec(build(b_ms=gain_case(-2)))
    assert "does not exclude zero in favor of B" in "\n".join(r_[1]) and "excludes zero in favor of B" not in "\n".join(r_[1]).replace("does not exclude zero in favor of B", ""), r_
    # the pairs are the ADJACENT ones (pair i = A_i with B_i): with A varying and B following it, the pairing matters
    # (A = 10.09, 9.91, ... has 0.9% noise; B = A - 0.12 is a 1.2% gain with zero spread of the adjacent differences; paired in reverse the spread is
    # 0.18 and the interval would include zero)
    a_i = [Fraction("10.09"), Fraction("9.91")] * 3
    follow = {c: [x - Fraction("0.12") for x in a_i] for c in CASES}
    r_ = dec(build(a_ms={c: a_i for c in CASES}, b_ms=follow))
    assert r_[0].startswith("ADOTAVEL"), ("adjacent pairs", r_)
    # the noise of A at EXACTLY 1.0% of the step is allowed: sd 2, mean 200, 6 values 201, 199, 203, 197, 200, 200
    a_1 = [Fraction(201), Fraction(199), Fraction(203), Fraction(197), Fraction(200), Fraction(200)]
    _, _, n_ = per_prompt(a_1, [x - 4 for x in a_1])
    assert n_ is False, "exactly 1.0% noise is within the limit"
    # per_prompt refuses any number of measured requests other than 6 per arm
    for n_req in (0, 1, 5, 7):
        try:
            per_prompt([Fraction(10)] * n_req, [Fraction(9)] * n_req)
            raise AssertionError(f"{n_req} measured requests accepted")
        except NoProof:
            pass
    # the case of each row is the script's
    for k in (3, 20):
        r = dec(build(b_ms=gain_case(3), tweak=lambda kk, row, k=k: row.update(case="p4" if row["case"] == "p2" else "p2") if kk == k else None))
        assert r[0] == "SEM PROVA", (k, r)
    # the hash must be 16 lower-case hex digits even when every request agrees with the others
    for bad_hash in ("zzzzzzzzzzzzzzzz", "abc", "0123456789ABCDEF", "0123456789abcdef0"):
        r = dec(build(b_ms=gain_case(3), tweak=lambda kk, row, h=bad_hash: row.update(out_hash=h)))
        assert r[0] == "SEM PROVA" and "16 lower-case hex digits" in r[1], (bad_hash, r)
    # a discarded request must also have a positive plain decimal time
    for k in (1, 2, 4):
        for bad in ("0", "0.0", "nan"):
            r = dec(build(b_ms=gain_case(3), tweak=lambda kk, row, k=k, bad=bad: row.update(ms_median=bad) if kk == k else None))
            assert r[0] == "SEM PROVA" and "ms_median" in r[1], (k, bad, r)
    # ---- the validity file ----
    for k, v in (("estado", "INVALIDA"), ("rc", "139"), ("rc", "1"), ("origin_criterio_sha256", "X"), ("origin_analisador_sha256", "X"), ("requests_sha256", "X")):
        assert dec(build(b_ms=gain_case(3)), {**good_v, k: v})[0] == "SEM PROVA", (k, v)
    for k in good_v:
        v = dict(good_v)
        del v[k]
        assert dec(build(b_ms=gain_case(3)), v)[0] == ("STOP" if k == "seguranca" else "SEM PROVA"), k
    # ---- the binaries, the safety stage and the verdict of the window against the preflight voucher (review 311, P1) ----
    ok_rows = build(b_ms=gain_case(3))
    assert dec(ok_rows)[0].startswith("ADOTAVEL")
    for k, bad in (("veredito", "REPROVA"), ("veredito", "SEM PROVA"), ("veredito", "ausente")):
        r = dec(ok_rows, {**good_v, k: bad})
        assert r[0] == "SEM PROVA" and "OK and VALIDO expected" in r[1], (k, bad, r)
    # review 312: a failed or unfinished SAFETY stage is not a decision: it STOPS the unit (class STOP), even with a divergent B and an INVALIDA/REPROVA validity
    for bad in ("FALHA", "ausente", "", "ok"):
        for extra in ({}, {"estado": "INVALIDA", "rc": "3", "veredito": "REPROVA"}):
            r = dec(ok_rows, {**good_v, "seguranca": bad, **extra})
            assert r[0] == "STOP" and "safety stage" in r[1], (bad, extra, r)
    v = dict(good_v); del v["seguranca"]
    assert dec(ok_rows, v)[0] == "STOP"
    # the other failures of the full window (B different from ref, rc 139, timeout, VRAM, noise) stay SEM PROVA (stop and report the number): safety OK, validity INVALIDA/REPROVA
    for extra in ({"estado": "INVALIDA", "rc": "3", "veredito": "REPROVA"}, {"estado": "INVALIDA", "rc": "139", "veredito": "SEM PROVA"}, {"estado": "INVALIDA", "rc": "124", "veredito": "SEM PROVA"}):
        r = dec(ok_rows, {**good_v, **extra})
        assert r[0] == "SEM PROVA", (extra, r)
    r = dec(build(b_ms=gain_case(3), tweak=lambda kk, row: row.update(out_hash="aaaaaaaaaaaaaaaa") if kk == 4 else None))
    assert r[0] == "SEM PROVA", r
    for k in ("bin_integra_sha256", "bin_encadeia_sha256"):
        for bad in ("ausente", "3" * 64, BI if k == "bin_encadeia_sha256" else BE, ""):
            r = dec(ok_rows, {**good_v, k: bad})
            assert r[0] == "SEM PROVA" and "preflight voucher" in r[1], (k, bad, r)
        v = dict(good_v)
        del v[k]
        assert dec(ok_rows, v)[0] == "SEM PROVA", k
        for bad_voucher in ("ausente", "", "G" * 64, "1" * 63, "A" * 64):   # a voucher hash that is not a sha256 never matches, not even a validity that repeats it
            r = dec(ok_rows, {**good_v, k: bad_voucher}, {**good_voucher, k: bad_voucher})
            assert r[0] == "SEM PROVA" and "not a sha256" in r[1], (k, bad_voucher, r)
        vo = dict(good_voucher)
        del vo[k]
        assert dec(ok_rows, None, vo)[0] == "SEM PROVA", k
        assert dec(ok_rows, None, {**good_voucher, k: "3" * 64})[0] == "SEM PROVA", k
    assert dec(ok_rows, None, {**good_voucher, "criterio_sha256": "X"})[0] == "SEM PROVA"
    vo = dict(good_voucher)
    del vo["criterio_sha256"]
    assert dec(ok_rows, None, vo)[0] == "SEM PROVA"
    # review 317 (P2): a voucher missing the script or a GGUF field, or with one that is not a sha256, is SEM PROVA; so is a script the window did not run
    for k in ("script_sha256", "gguf_identity_sha256", "gguf_sha256"):
        vo = dict(good_voucher)
        del vo[k]
        r = dec(ok_rows, None, vo)
        assert r[0] == "SEM PROVA" and "not a sha256" in r[1], (k, r)
        for bad in ("invalid", "", "G" * 64, "1" * 63, "A" * 64):
            r = dec(ok_rows, None, {**good_voucher, k: bad})
            assert r[0] == "SEM PROVA" and "not a sha256" in r[1], (k, bad, r)
    r = dec(ok_rows, None, {**good_voucher, "script_sha256": "7" * 64})
    assert r[0] == "SEM PROVA" and "script" in r[1], r
    v = dict(good_v)
    del v["origin_script_sha256"]
    assert dec(ok_rows, v)[0] == "SEM PROVA"
    # review 318 (P2): the collected voucher bytes must be the ones the window checked
    r = dec(ok_rows, None, {**good_voucher, "_bytes_sha256": "9" * 64})
    assert r[0] == "SEM PROVA" and "preflight_sha256" in r[1], r
    v = dict(good_v)
    del v["preflight_sha256"]
    assert dec(ok_rows, v)[0] == "SEM PROVA"
    # ---- the files: missing table, missing validity, internal error, end to end with the real hashes ----
    with tempfile.TemporaryDirectory() as d:
        buf = io_capture(lambda: run(d))
        assert buf[0] == 4 and buf[1].startswith("STOPS THE UNIT (report to exec): validity missing or incomplete") and "DECISAO" not in buf[1], buf   # review 313: a missing validity is the same class as a safety failure
        rows = build(b_ms=gain_case(3))
        table = os.path.join(d, "r3ab.requests.tsv")
        with open(table, "w", encoding="utf-8") as f:
            f.write("\t".join(COLUMNS) + "\n" + "".join("\t".join(r[c] for c in COLUMNS) + "\n" for r in rows))
        buf = io_capture(lambda: run(d))
        assert buf[0] == 4 and "validity missing or incomplete" in buf[1] and "unreadable" in buf[1] and "DECISAO" not in buf[1], buf
        validity = os.path.join(d, "validade-r3ab.txt")
        voucher_path = os.path.join(d, ".preflight-ok")
        def voucher_text(**over):
            vo = {"criterio_sha256": sha256_file(os.path.join(here, "CRITERIO.md")), "script_sha256": SC, "bin_integra_sha256": BI, "bin_encadeia_sha256": BE, "gguf_identity_sha256": GI, "gguf_sha256": GS}
            vo.update(over)
            return "R3AB-PREFLIGHT v1\n" + "".join(f"{k}={x}\n" for k, x in vo.items()) + "FIM-PREFLIGHT\n"
        PS = hashlib.sha256(voucher_text().encode()).hexdigest()   # the voucher the window checked
        def write_voucher(**over):
            with open(voucher_path, "w", encoding="utf-8") as f:
                f.write(voucher_text(**over))
        def write_validity(**over):
            v = {"estado": "VALIDA", "rc": "0", "seguranca": "OK", "veredito": "VALIDO", "bin_integra_sha256": BI, "bin_encadeia_sha256": BE, "origin_criterio_sha256": sha256_file(os.path.join(here, "CRITERIO.md")), "origin_analisador_sha256": sha256_file(os.path.abspath(__file__)), "origin_script_sha256": SC, "preflight_sha256": PS, "requests_sha256": sha256_file(table)}
            v.update(over)
            with open(validity, "w", encoding="utf-8") as f:
                f.write("R3AB-VALIDADE v1\n" + "".join(f"{k}={x}\n" for k, x in v.items()) + "FIM-VALIDADE\n")
        write_validity()
        r = io_capture(lambda: run(d))   # the validity is fine but there is no preflight voucher
        assert r[0] == 4 and "preflight voucher missing" in r[1] and "DECISAO" not in r[1], r   # review 314: a MISSING voucher is a copy/infrastructure failure (stops the unit); present but malformed or different stays SEM PROVA below
        write_voucher()
        buf = io_capture(lambda: run(d))
        assert buf[0] == 0 and "DECISAO: ADOTAVEL" in buf[1], buf
        for over in ({"gguf_sha256": "7" * 64}, {"gguf_identity_sha256": "7" * 64}):   # review 318: another well formed GGUF hash is a different voucher
            write_voucher(**over)
            r = io_capture(lambda: run(d))
            assert r[0] == 3 and "DECISAO: SEM PROVA" in r[1] and "preflight_sha256" in r[1], (over, r)
        write_voucher()
        for over in ({"bin_integra_sha256": "3" * 64}, {"bin_encadeia_sha256": "3" * 64}, {"criterio_sha256": "4" * 64}):
            write_voucher(**over)
            r = io_capture(lambda: run(d))
            assert r[0] == 3 and "voucher" in r[1], (over, r)
        with open(voucher_path, "w", encoding="utf-8") as f:
            f.write("R3AB-PREFLIGHT v2\nbin_integra_sha256=" + BI + "\nFIM-PREFLIGHT\n")
        r = io_capture(lambda: run(d))
        assert r[0] == 3 and "voucher without its header" in r[1], r
        with open(voucher_path, "w", encoding="utf-8") as f:
            f.write("R3AB-PREFLIGHT v1\ncriterio_sha256=" + sha256_file(os.path.join(here, "CRITERIO.md")) + "\nbin_integra_sha256=" + BI + "\nbin_integra_sha256=" + BI + "\nbin_encadeia_sha256=" + BE + "\nFIM-PREFLIGHT\n")
        r = io_capture(lambda: run(d))
        assert r[0] == 3 and "voucher repeats" in r[1], r
        with open(voucher_path, "w", encoding="utf-8") as f:
            f.write("R3AB-PREFLIGHT v1\ncriterio_sha256=" + sha256_file(os.path.join(here, "CRITERIO.md")) + "\nbin_integra_sha256=" + BI + "\nbin_encadeia_sha256=" + BE + "\n")
        r = io_capture(lambda: run(d))
        assert r[0] == 3 and "end marker is missing, repeated or not the last content line" in r[1], r
        write_voucher()
        for over in ({"veredito": "REPROVA"}, {"bin_integra_sha256": "ausente"}, {"bin_encadeia_sha256": "ausente"}, {"estado": "INVALIDA", "rc": "3", "veredito": "REPROVA"}):
            write_validity(**over)
            r = io_capture(lambda: run(d))
            assert r[0] == 3 and "SEM PROVA" in r[1], (over, r)
        # review 312: safety FALHA/ausente = STOPS THE UNIT, rc 4, no `DECISAO:` line, with or without the table (the stopped window has none)
        for over in ({"seguranca": "FALHA"}, {"seguranca": "ausente", "estado": "INVALIDA", "rc": "3", "veredito": "ausente"}):
            write_validity(**over)
            for with_table in (True, False):
                hold = table + ".hold"
                if not with_table:
                    os.rename(table, hold)
                r = io_capture(lambda: run(d))
                if not with_table:
                    os.rename(hold, table)
                assert r[0] == 4 and "STOPS THE UNIT (report to exec)" in r[1] and "DECISAO" not in r[1] and "SEM PROVA" not in r[1], (over, with_table, r)
        write_validity()
        write_validity(requests_sha256="0" * 64)
        assert io_capture(lambda: run(d))[0] == 3
        def raw_validity(lines):
            with open(validity, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        def full(**over):
            v = {"estado": "VALIDA", "rc": "0", "seguranca": "OK", "veredito": "VALIDO", "bin_integra_sha256": BI, "bin_encadeia_sha256": BE, "origin_criterio_sha256": sha256_file(os.path.join(here, "CRITERIO.md")), "origin_analisador_sha256": sha256_file(os.path.abspath(__file__)), "origin_script_sha256": SC, "preflight_sha256": PS, "requests_sha256": sha256_file(table)}
            v.update(over)
            return [f"{k}={x}" for k, x in v.items()]
        raw_validity(["R3AB-VALIDADE v1"] + full())   # all the fields, no end marker
        r = io_capture(lambda: run(d))
        assert r[0] == 4 and "end marker" in r[1] and "DECISAO" not in r[1], r
        raw_validity(["R3AB-VALIDADE v2"] + full() + ["FIM-VALIDADE"])   # another header
        r = io_capture(lambda: run(d))
        assert r[0] == 4 and "header" in r[1] and "DECISAO" not in r[1], r
        raw_validity(["R3AB-VALIDADE v1", "estado=INVALIDA"] + full() + ["FIM-VALIDADE"])   # a repeated field (the last one would win)
        r = io_capture(lambda: run(d))
        assert r[0] == 3 and "repeats" in r[1], r
        write_validity()
        # an unexpected error in the decision is SEM PROVA with rc 3, on a table and a validity that would otherwise decide
        global decide
        real_decide = decide
        try:
            decide = lambda *a, **k: 1 / 0
            r = io_capture(lambda: run(d))
            assert r[0] == 3 and "internal analyzer error: ZeroDivisionError" in r[1], r
            r = io_capture(lambda: run(d, 6))   # review 316: the alert also goes with the fail-closed internal error (validity rc=0)
            assert r[0] == 3 and "internal analyzer error: ZeroDivisionError" in r[1] and r[1].count("ATENCAO: envelope rc 6 (restauracao do servico)") == 1, r
            decide = lambda *a, **k: (_ for _ in ()).throw(KeyError("x"))
            r = io_capture(lambda: run(d))
            assert r[0] == 3 and "internal analyzer error: KeyError" in r[1], r
        finally:
            decide = real_decide
        with open(table, "a", encoding="utf-8") as f:
            f.write("garbage\n")
        assert io_capture(lambda: run(d))[0] == 3                                                      # the table changed after the validity: refused
        with open(validity, "w", encoding="utf-8") as f:
            f.write("R3AB-VALIDADE v1\nestado=VALIDA\n")
        assert io_capture(lambda: run(d))[0] == 4                                                      # no end marker: the validity is incomplete (stops the unit)
    # review 314: the envelope rc reaches the point that classifies the window (complete validity, safety OK, 3% gain table)
    with tempfile.TemporaryDirectory() as d:
        write_fixture(d, 3)
        for erc, want in ((None, 0), (0, 0)):
            r = io_capture(lambda: run(d, erc))
            assert r[0] == want and "DECISAO: ADOTAVEL" in r[1], (erc, r)
        for erc in (124, 4, 130, 137, 143):   # review 315: the window did not finish cleanly: SEM PROVA before any statistics
            r = io_capture(lambda: run(d, erc))
            assert r[0] == 3 and "DECISAO: SEM PROVA" in r[1] and f"the envelope ended with rc {erc}" in r[1] and "ADOTAVEL" not in r[1], (erc, r)
        for erc in (5, 6):   # the service restore failed AFTER the command (rc 0): the decision stands, with the attention line
            r = io_capture(lambda: run(d, erc))
            assert r[0] == 0 and f"ATENCAO: envelope rc {erc} (restauracao do servico), decisao mantida" in r[1] and "DECISAO: ADOTAVEL" in r[1], (erc, r)
        # review 316: the restore alert ATENCAO also goes with a SEM PROVA decided after the envelope rc, but ONLY when the validity says rc=0 (a validity with the envelope's own rc is the window's failure, e.g. the 6 of the log sanitizing)
        vp1, tp1, op1 = (os.path.join(d, n) for n in ("validade-r3ab.txt", "r3ab.requests.tsv", ".preflight-ok"))
        vkeep, tkeep, okeep = (open(x, encoding="utf-8").read() for x in (vp1, tp1, op1))
        def att(erc):
            return f"ATENCAO: envelope rc {erc} (restauracao do servico)"
        rows_n = build(a_ms=noisy_a(Fraction(10, 100)), b_ms={c: [Fraction("9.8")] * 6 for c in CASES})
        with open(tp1, "w", encoding="utf-8") as f:
            f.write("\t".join(COLUMNS) + "\n" + "".join("\t".join(r[c] for c in COLUMNS) + "\n" for r in rows_n))
        with open(vp1, "w", encoding="utf-8") as f:
            f.write(re.sub(r"requests_sha256=.*", "requests_sha256=" + sha256_file(tp1), vkeep))
        for erc in (5, 6):
            r = io_capture(lambda: run(d, erc))
            assert r[0] == 3 and "DECISAO: SEM PROVA" in r[1] and "noise" in r[1] and r[1].count(att(erc)) == 1, (erc, r)   # noise above the limit: SEM PROVA with ONE alert
        r = io_capture(lambda: run(d, 0))
        assert r[0] == 3 and "noise" in r[1] and "ATENCAO" not in r[1], r
        with open(tp1, "w", encoding="utf-8") as f:
            f.write(tkeep)
        with open(vp1, "w", encoding="utf-8") as f:
            f.write(vkeep)
        os.rename(tp1, tp1 + ".hold")
        r = io_capture(lambda: run(d, 6))   # unreadable table
        assert r[0] == 3 and "DECISAO: SEM PROVA" in r[1] and r[1].count(att(6)) == 1, r
        os.rename(tp1 + ".hold", tp1)
        with open(op1, "w", encoding="utf-8") as f:
            f.write("lixo\n")
        r = io_capture(lambda: run(d, 5))   # malformed voucher
        assert r[0] == 3 and "DECISAO: SEM PROVA" in r[1] and r[1].count(att(5)) == 1, r
        with open(op1, "w", encoding="utf-8") as f:
            f.write(okeep)
        for erc, vrc in ((6, "6"), (5, "6"), (6, "3")):   # the validity does NOT say rc=0: no restore alert, and no "restauracao" at all
            with open(vp1, "w", encoding="utf-8") as f:
                f.write(vkeep.replace("estado=VALIDA\n", "estado=INVALIDA\n").replace("\nrc=0\n", f"\nrc={vrc}\n"))
            r = io_capture(lambda: run(d, erc))
            assert r[0] == 3 and "DECISAO: SEM PROVA" in r[1] and "ATENCAO" not in r[1] and "restauracao" not in r[1], (erc, vrc, r)
        with open(vp1, "w", encoding="utf-8") as f:
            f.write(vkeep)
        # review 316: an undecodable voucher that is PRESENT is malformed (after the envelope rc): 255 stops, 124 is the timeout class, 0 is SEM PROVA by integrity; an undecodable validity has no readable structure: the unit stops
        with open(op1, "wb") as f:
            f.write(b"R3AB-PREFLIGHT v1\n\xff\xfe\nFIM-PREFLIGHT\n")
        r = io_capture(lambda: run(d, 255))
        assert r[0] == 4 and "envelope rc 255 unexpected" in r[1] and "DECISAO" not in r[1], r
        r = io_capture(lambda: run(d, 124))
        assert r[0] == 3 and "the envelope ended with rc 124" in r[1], r
        r = io_capture(lambda: run(d, 0))
        assert r[0] == 3 and "not decodable" in r[1] and "DECISAO: SEM PROVA" in r[1], r
        with open(op1, "w", encoding="utf-8") as f:
            f.write(okeep)
        with open(vp1, "wb") as f:
            f.write(b"\xff\xfe\x00 no marker")
        r = io_capture(lambda: run(d, 0))
        assert r[0] == 4 and "validity missing or incomplete" in r[1] and "DECISAO" not in r[1], r
        with open(vp1, "w", encoding="utf-8") as f:
            f.write(vkeep)
        for erc in (255, 2, 3, 99, 1):   # anything else (ssh 255, 2, 3, unknown): the unit STOPS, no decision
            r = io_capture(lambda: run(d, erc))
            assert r[0] == 4 and f"STOPS THE UNIT (report to exec): envelope rc {erc} unexpected (check remote, collect again)" in r[1] and "DECISAO" not in r[1], (erc, r)
        # the window's own rc 3 relayed by the envelope (validity rc=3, INVALIDA): the validity decides, SEM PROVA; any other rc that does not match the validity still stops the unit
        vp0 = os.path.join(d, "validade-r3ab.txt")
        vgood0 = open(vp0, encoding="utf-8").read()
        assert "estado=VALIDA\n" in vgood0 and "\nrc=0\n" in vgood0
        RID, OTHER = "20261128-190000-0123456789abcdef", "20261128-185959-fedcba9876543210"
        inval = vgood0.replace("estado=VALIDA\n", "estado=INVALIDA\n").replace("\nrc=0\n", "\nrc=3\n")
        def put_validity(text):
            with open(vp0, "w", encoding="utf-8") as f:
                f.write(text)
        put_validity(inval.replace("FIM-VALIDADE\n", f"execucao={RID}\nFIM-VALIDADE\n"))
        r = io_capture(lambda: run(d, 3, RID))   # the validity PROVES it is of this run (its run id) and says rc=3: the relay, the validity decides
        assert r[0] == 3 and "DECISAO: SEM PROVA" in r[1] and "STOPS" not in r[1], r
        r = io_capture(lambda: run(d, 2, RID))
        assert r[0] == 4 and "envelope rc 2 unexpected" in r[1], r
        r = io_capture(lambda: run(d, 3))   # no run id handed over: the analyzer never matches absence, so it stops before classifying the rc (review 325)
        assert r[0] == 4 and "envelope rc 3 unexpected" in r[1], r
        r = io_capture(lambda: run(d, 3, OTHER))   # a validity of ANOTHER run (stale): stops
        assert r[0] == 4 and "the validity is not from this run" in r[1] and "envelope rc 3 unexpected" not in r[1], r
        put_validity(inval)   # a validity without any run id
        r = io_capture(lambda: run(d, 3, RID))
        assert r[0] == 4 and "the validity is not from this run (execucao=None" in r[1], r
        r = io_capture(lambda: run(d, 3))   # neither the validity nor the call has a run id: absence never matches absence
        assert r[0] == 4 and "envelope rc 3 unexpected" in r[1], r
        put_validity(vgood0.replace("FIM-VALIDADE\n", f"execucao={RID}\nFIM-VALIDADE\n"))
        r = io_capture(lambda: run(d, 3, RID))
        assert r[0] == 4 and "envelope rc 3 unexpected" in r[1], r   # rc 3 with a VALIDA validity (rc=0), even of this run: not the window's rc
        # review 325: with the launcher's run id, a validity from ANOTHER run never decides, whatever the envelope rc (0, 5, 6): STOPS THE UNIT
        put_validity(vgood0.replace("FIM-VALIDADE\n", f"execucao={OTHER}\nFIM-VALIDADE\n"))
        for erc in (0, 5, 6):
            r = io_capture(lambda: run(d, erc, RID))
            assert r[0] == 4 and f"the validity is not from this run (execucao={OTHER}, expected {RID})" in r[1] and "DECISAO" not in r[1], (erc, r)
        put_validity(vgood0.replace("FIM-VALIDADE\n", f"execucao={RID}\nFIM-VALIDADE\n"))
        r = io_capture(lambda: run(d, 0, RID))
        assert r[0] == 0 and "DECISAO: ADOTAVEL" in r[1], r   # the same fixture with the RIGHT run id still decides
        put_validity(vgood0)
        # review 315: fixed precedence (voucher missing > envelope rc > table > statistics)
        tpath, opath = os.path.join(d, "r3ab.requests.tsv"), os.path.join(d, ".preflight-ok")
        tdata, odata = open(tpath, encoding="utf-8").read(), open(opath, encoding="utf-8").read()
        os.rename(tpath, tpath + ".hold")
        r = io_capture(lambda: run(d))
        assert r[0] == 3 and "DECISAO: SEM PROVA" in r[1], r   # only the table missing
        for erc in (6, 124):   # the table is classified AFTER the envelope rc: a missing table with an envelope rc that is SEM PROVA or an attention is still SEM PROVA (the table)
            r = io_capture(lambda: run(d, erc))
            assert r[0] == 3 and "DECISAO: SEM PROVA" in r[1] and "ADOTAVEL" not in r[1], (erc, r)
        r = io_capture(lambda: run(d, 255))
        assert r[0] == 4 and "envelope rc 255 unexpected" in r[1] and "DECISAO" not in r[1], r   # the envelope rc (unexpected: the unit stops) comes BEFORE the table
        os.rename(opath, opath + ".hold")
        for erc in (None, 0, 124, 255, 6):
            r = io_capture(lambda: run(d, erc))
            assert r[0] == 4 and "preflight voucher missing" in r[1] and "DECISAO" not in r[1], (erc, r)   # both missing, or the voucher missing with any envelope rc: the unit stops
        os.rename(tpath + ".hold", tpath)
        for erc in (None, 124, 255):
            r = io_capture(lambda: run(d, erc))
            assert r[0] == 4 and "preflight voucher missing" in r[1] and "DECISAO" not in r[1], (erc, r)   # only the voucher missing
        os.rename(opath + ".hold", opath)
        assert io_capture(lambda: run(d))[0] == 0
        # a voucher whose end marker is not the last content line is SEM PROVA (same table that decides normally with a sound voucher)
        vlines = odata.split("\n")[:-1]
        assert vlines[0] == "R3AB-PREFLIGHT v1" and vlines[-1] == "FIM-PREFLIGHT"
        for bad in ("\n".join([vlines[0], "FIM-PREFLIGHT"] + vlines[1:-1]) + "\n",    # marker at the start of the body, every field after it
                    odata + "FIM-PREFLIGHT\n",                                       # repeated
                    odata + vlines[1] + "\n",                                        # followed by a field
                    odata + "\n"):                                                   # more than ONE final line break
            with open(opath, "w", encoding="utf-8") as f:
                f.write(bad)
            r = io_capture(lambda: run(d))
            assert r[0] == 3 and "DECISAO: SEM PROVA" in r[1] and "voucher" in r[1], (bad[:50], r)
            try:   # review 319: the byte hash already refuses any change; the PARSE must refuse these shapes on its own as well
                read_voucher(opath)
                parsed = True
            except NoProof:
                parsed = False
            assert not parsed, ("the voucher parse accepted a malformed shape", bad[:50])
        with open(opath, "w", encoding="utf-8") as f:
            f.write("lixo\n")   # a voucher present but malformed is SEM PROVA only AFTER the envelope rc (and the table): an unexpected envelope rc stops the unit first
        r = io_capture(lambda: run(d, 255))
        assert r[0] == 4 and "envelope rc 255 unexpected" in r[1] and "DECISAO" not in r[1], r
        r = io_capture(lambda: run(d, 124))
        assert r[0] == 3 and "the envelope ended with rc 124" in r[1], r
        with open(opath, "w", encoding="utf-8") as f:
            f.write(odata.rstrip("\n"))   # review 318: the parse accepts no final line break, but the bytes are no longer the ones the window checked
        r = io_capture(lambda: run(d))
        assert r[0] == 3 and "preflight_sha256" in r[1], r
        with open(opath, "w", encoding="utf-8") as f:
            f.write(odata)
        # the validity tolerates ONE final line break only
        vp = os.path.join(d, "validade-r3ab.txt")
        vgood = open(vp, encoding="utf-8").read()
        with open(vp, "w", encoding="utf-8") as f:
            f.write(vgood + "\n")
        r = io_capture(lambda: run(d))
        assert r[0] == 4 and "validity missing or incomplete" in r[1], r
        with open(vp, "w", encoding="utf-8") as f:
            f.write(vgood)
        assert io_capture(lambda: run(d))[0] == 0
        # the validity must END with the marker: a marker in the middle or lines after it stop the unit (rc 4, no decision); the final line break alone is fine
        vpath = os.path.join(d, "validade-r3ab.txt")
        good = open(vpath, encoding="utf-8").read()
        assert good.endswith("FIM-VALIDADE\n")
        lines = good.split("\n")[:-1]
        for bad in ("\n".join([lines[0], "FIM-VALIDADE"] + lines[1:-1]) + "\n",       # marker right after the header, every field after it
                    good + "extra=1\n",                                                 # a line after the marker
                    good + "FIM-VALIDADE\n",                                            # a second marker
                    "\n".join(lines[:-1] + ["FIM-VALIDADE", "estado=VALIDA"]) + "\n"):  # the marker followed by a field
            with open(vpath, "w", encoding="utf-8") as f:
                f.write(bad)
            r = io_capture(lambda: run(d))
            assert r[0] == 4 and "validity missing or incomplete" in r[1] and "DECISAO" not in r[1], (bad[:60], r)
        with open(vpath, "w", encoding="utf-8") as f:
            f.write(good)
        assert io_capture(lambda: run(d))[0] == 0
    # review 315: the fixture generator never overwrites a real result: a destination that holds ANY of the three files is refused before the first write
    with tempfile.TemporaryDirectory() as d:
        write_fixture(d, 3)   # a new destination works
        names = ("r3ab.requests.tsv", "validade-r3ab.txt", ".preflight-ok")
        before = {n: sha256_file(os.path.join(d, n)) for n in names}
        try:
            write_fixture(d, 0)
            raise AssertionError("the fixture overwrote a destination that had all three files")
        except SystemExit:
            pass
        assert {n: sha256_file(os.path.join(d, n)) for n in names} == before
        for keep in names:   # holding only ONE of the three is also refused, and nothing else is created
            with tempfile.TemporaryDirectory() as d2:
                with open(os.path.join(d2, keep), "w", encoding="utf-8") as f:
                    f.write("real\n")
                try:
                    write_fixture(d2, 3)
                    raise AssertionError("the fixture accepted a destination holding " + keep)
                except SystemExit:
                    pass
                assert os.listdir(d2) == [keep] and open(os.path.join(d2, keep), encoding="utf-8").read() == "real\n"
    print("autoteste ok")


def io_capture(fn):
    import contextlib
    import io
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        rc = fn()
    return rc, b.getvalue()


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "autoteste":
        autoteste()
    elif len(sys.argv) == 2 and os.path.isdir(sys.argv[1]):
        print("REANALISE: sem rc do envelope nem id da execucao; nao vale como decisao da janela (a decisao e a do lancador, com --envelope-rc e --run-id)")
        sys.exit(run(sys.argv[1]))
    elif len(sys.argv) == 6 and sys.argv[1] == "--envelope-rc" and re.fullmatch(r"[0-9]{1,3}", sys.argv[2]) and int(sys.argv[2]) <= 255 and sys.argv[3] == "--run-id" and re.fullmatch(RUN_ID_RE, sys.argv[4]) and os.path.isdir(sys.argv[5]):
        sys.exit(run(sys.argv[5], int(sys.argv[2]), sys.argv[4]))   # review 315: the launcher also hands over the run id it generated (the proof that the validity is of THIS run)   # review 314: the launcher hands over the rc the envelope returned (validated: 0..255)   # review 326: the envelope rc is only accepted together with the run id (the 4-argument branch is gone)
    elif len(sys.argv) in (4, 5) and sys.argv[1] == "fixture" and os.path.isdir(sys.argv[2]) and re.fullmatch(r"[0-9]{1,2}", sys.argv[3]) and (len(sys.argv) == 4 or sys.argv[4] == "@EXEC@" or re.fullmatch(RUN_ID_RE, sys.argv[4])):
        write_fixture(sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) == 5 else None)   # test aid: a complete window result (table, validity, voucher) with the given gain in %
    else:
        print("usage: analisa-r3ab.py --envelope-rc N --run-id ID <dir> | <dir> (reanalise) | autoteste | fixture <dir> <gain%> [run-id]", file=sys.stderr)
        sys.exit(2)
