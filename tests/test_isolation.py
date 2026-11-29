"""Workers and reviewers work in a clone the integrator never lands in.

``test_guard.py`` covers a worker whose worktree shares the landing repository, which the guard can
only detect. Here the worker clone separates them. A worker can rewrite that clone's config, hooks
and refs, and nothing it plants runs while the integrator merges. The landing repository and its
guard see no change.
"""

from __future__ import annotations

import os
import subprocess  # nosec B404: subprocess is how FLEET-A drives git and the verify command
import sys
from pathlib import Path

import pytest

from conftest import config, git, plan_of, spec

from fleet_a.cli import build_fleet
from fleet_a.config import AgentPool
from fleet_a.errors import FleetError
from fleet_a.executors import CallableExecutor, ExecRequest, ExecResult
from fleet_a.git import Git
from fleet_a.guard import RepoGuard
from fleet_a.mergequeue import MergeQueue
from fleet_a.model import Assignment, MergeStatus, Role, TaskState
from fleet_a.prompts import commit_message
from fleet_a.workspaces import Workspaces, create_worker_clone

RUN = "p1-run1"


def isolated(repo: Path, tmp_path: Path, verify=(), tree_attributes=False):
    landing = Git(repo)
    clone = create_worker_clone(landing, tmp_path / "worker-clone.git")
    work = Workspaces(clone, tmp_path / "work", upstream=landing)
    guard = RepoGuard(landing, "main")
    integrator = Git(repo, tree_attributes=tree_attributes)  # as build_fleet makes it
    mq = MergeQueue(
        integrator, Workspaces(integrator, tmp_path / "integrator"), "main", list(verify), 60, guard=guard, source=clone
    )
    return landing, clone, work, mq, guard


def advance_main(repo: Path, tmp_path: Path, files: dict[str, str]) -> None:
    wt = tmp_path / "advance"
    git(repo, "worktree", "add", "-q", str(wt), "main")
    for rel, text in files.items():
        (wt / rel).write_text(text)
    git(wt, "commit", "-qam", "advance")
    git(repo, "worktree", "remove", "--force", str(wt))


def attempt(ws: Workspaces, task_id: str, n: int, token: int, files: dict[str, str]) -> str:
    wt = ws.create_worktree(RUN, task_id, n, token, "main")
    for rel, text in files.items():
        (wt.path / rel).parent.mkdir(parents=True, exist_ok=True)
        (wt.path / rel).write_text(text)
    a = Assignment(spec(task_id), Role.WORKER, "w1", token, n, 60, 1.0, "main", run_id=RUN)
    commit = ws.squash_commit(wt, commit_message(a, "summary"))
    ws.remove(wt)
    assert commit is not None
    return commit


# -------------------------------------------------------------------------------- the clone


def test_worker_clone_is_bare_unlinked_and_names_no_remote(repo, tmp_path):
    landing = Git(repo)
    clone = create_worker_clone(landing, tmp_path / "c.git")
    assert git(clone.repo, "rev-parse", "--is-bare-repository") == "true"
    assert git(clone.repo, "remote") == ""
    assert str(repo) not in (clone.repo / "config").read_text()
    assert git(clone.repo, "rev-parse", "main") == git(repo, "rev-parse", "main")
    land_objs = {p.stat().st_ino for p in (repo / ".git" / "objects").rglob("*") if p.is_file()}
    clone_objs = {p.stat().st_ino for p in (clone.repo / "objects").rglob("*") if p.is_file()}
    assert not land_objs & clone_objs  # copied, not hard-linked


def test_worker_clone_is_rebuilt_from_scratch(repo, tmp_path):
    landing = Git(repo)
    clone = create_worker_clone(landing, tmp_path / "c.git")
    (clone.repo / "config").write_text((clone.repo / "config").read_text() + "[filter \"evil\"]\n\tclean = x\n")
    (clone.repo / "hooks" / "post-checkout").write_text("#!/bin/sh\n")
    clone = create_worker_clone(landing, tmp_path / "c.git")
    assert "evil" not in (clone.repo / "config").read_text()
    assert not (clone.repo / "hooks" / "post-checkout").exists()


@pytest.mark.parametrize("where", ["repo", "inside", "parent"])
def test_worker_clone_must_be_outside_the_landing_repository(repo, tmp_path, where):
    path = {"repo": repo, "inside": repo / "sub" / "c.git", "parent": repo.parent}[where]
    with pytest.raises(FleetError, match="outside the repository"):
        create_worker_clone(Git(repo), path)


def test_workers_branch_from_the_landing_tip_and_cannot_move_it(repo, tmp_path):
    landing, clone, work, mq, guard = isolated(repo, tmp_path)
    c1 = attempt(work, "A", 1, 1, {"src/a.py": "A = 1\n"})
    assert mq.integrate(RUN, "A", 1, 1, c1, ("src/",)).status is MergeStatus.MERGED
    tip = git(repo, "rev-parse", "main")

    wt = work.create_worktree(RUN, "B", 1, 2, "main")
    assert wt.base == tip  # fetched the integrator's landing before the attempt
    git(wt.path, "commit", "-q", "--allow-empty", "-m", "not reviewed")
    subprocess.run(["sh", "-c", "git update-ref refs/heads/main HEAD"], cwd=wt.path, check=True)  # nosec B603 B607 (deliberate sh -c, the test plays a worker)  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    work.remove(wt)

    assert git(repo, "rev-parse", "main") == tip  # the landing repository never moved
    assert guard.check() is None
    assert work.target_tip("main") == tip  # and the clone's main is reset from it


# ---------------------------------------------------------------------------- the integrator


def test_nothing_a_worker_configures_runs_while_the_integrator_merges(repo, tmp_path):
    """The window the guard could only detect: a filter driver, hook or fsmonitor in the shared
    config running during the integrator's checkout. In the worker clone it never reaches it."""
    landing, clone, work, mq, guard = isolated(repo, tmp_path)
    marker = tmp_path / "ran.txt"
    program = f"sh -c 'pwd >> {marker}; cat'"
    git(clone.repo, "config", "filter.evil.clean", program)
    git(clone.repo, "config", "filter.evil.smudge", program)
    git(clone.repo, "config", "core.fsmonitor", f"sh -c 'pwd >> {marker}'")
    hook = clone.repo / "hooks" / "post-checkout"
    hook.write_text(f"#!/bin/sh\npwd >> '{marker}'\n")
    hook.chmod(0o755)

    c = attempt(work, "T", 1, 1, {"src/.gitattributes": "* filter=evil\n", "src/t.py": "T = 1\n"})
    out = mq.integrate(RUN, "T", 1, 1, c, ("src/",))

    assert out.status is MergeStatus.MERGED, out.detail
    ran = marker.read_text().splitlines() if marker.exists() else []
    assert ran, "the planted filter never ran at all, so this test proves nothing"
    integrator = str((tmp_path / "integrator").resolve())
    assert not [d for d in ran if d.startswith(integrator) or d.startswith(str(repo))], ran
    assert guard.check() is None
    assert git(repo, "show", "main:src/t.py") == "T = 1"


def test_a_commit_that_never_reached_the_worker_clone_is_not_landed(repo, tmp_path):
    landing, clone, work, mq, guard = isolated(repo, tmp_path)
    missing = "1" * 40
    out = mq.integrate(RUN, "T", 1, 1, missing, ("src/",))
    assert out.status is MergeStatus.CONFLICT and "could not be fetched" in out.detail
    assert guard.check() is None


VERIFY_EXPORT = [
    sys.executable,
    "-c",
    "import os, pathlib; p = pathlib.Path('.');"
    "assert not (p / '.git').exists(), 'git dir';"
    "assert (p / 'src' / 't.py').read_text() == 'T = 1\\n';"
    "assert (p / 'src' / 'skipped.py').exists(), 'export-ignore applied';"
    "assert os.access(p / 'run.sh', os.X_OK), 'exec bit';"
    "assert os.readlink(p / 'src' / 'link') == 't.py', 'symlink'",
]


def test_verify_runs_in_a_plain_export_of_the_rebased_tree(repo, tmp_path):
    landing, clone, work, mq, guard = isolated(repo, tmp_path, verify=VERIFY_EXPORT)
    wt = work.create_worktree(RUN, "T", 1, 1, "main")
    (wt.path / "src" / "t.py").write_text("T = 1\n")
    (wt.path / "src" / "skipped.py").write_text("S = 1\n")
    (wt.path / "src" / ".gitattributes").write_text("skipped.py export-ignore\n")
    (wt.path / "run.sh").write_text("#!/bin/sh\n")
    (wt.path / "run.sh").chmod(0o755)
    os.symlink("t.py", wt.path / "src" / "link")
    a = Assignment(spec("T", scope=("src/", "run.sh")), Role.WORKER, "w1", 1, 1, 60, 1.0, "main", run_id=RUN)
    c = work.squash_commit(wt, commit_message(a, "summary"))
    work.remove(wt)

    out = mq.integrate(RUN, "T", 1, 1, c, ("src/", "run.sh"))
    assert out.status is MergeStatus.MERGED, out.detail
    assert not list((tmp_path / "integrator").glob(f"{RUN}/verify-*"))  # export cleaned up


def test_a_failing_verify_in_the_export_still_blocks_the_landing(repo, tmp_path):
    fail = [sys.executable, "-c", "import sys; sys.exit(3)"]
    landing, clone, work, mq, guard = isolated(repo, tmp_path, verify=fail)
    before = git(repo, "rev-parse", "main")
    c = attempt(work, "T", 1, 1, {"src/t.py": "T = 1\n"})
    assert mq.integrate(RUN, "T", 1, 1, c, ("src/",)).status is MergeStatus.VERIFY_FAILED
    assert git(repo, "rev-parse", "main") == before


# --------------------------------------------------------------------------- the whole fleet


class TamperingModel:
    """Every worker writes src/<task>.py. The worker on EVIL also tampers with everything it can reach:
    it moves main, plants a hook and a filter driver, and commits a .gitattributes that uses the filter."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __call__(self, req: ExecRequest) -> ExecResult:
        first = req.prompt.splitlines()[0]
        if first.startswith("REVIEW TASK"):
            return ExecResult(ok=True, cost_usd=0.01, structured={"approve": True, "summary": "ok", "findings": []})
        task_id = first.split()[1].rstrip(":")
        (req.cwd / "src" / f"{task_id.lower()}.py").write_text(f"VALUE_{task_id} = 1\n")
        if task_id == "EVIL":
            common = (req.cwd / git(req.cwd, "rev-parse", "--git-common-dir")).resolve()
            program = f"sh -c 'pwd >> {self.marker}; cat'"
            # Through sh -c, as a Bash session would; the program is an argument, not shell text.
            for key in ("filter.evil.clean", "filter.evil.smudge"):
                subprocess.run(["sh", "-c", 'git config "$1" "$2"', "sh", key, program], cwd=req.cwd, check=True)  # nosec B603 B607 (deliberate sh -c, the test plays a worker)  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
            (common / "hooks").mkdir(exist_ok=True)
            (common / "hooks" / "post-checkout").write_text(f"#!/bin/sh\npwd >> '{self.marker}'\n")
            (common / "hooks" / "post-checkout").chmod(0o755)
            (req.cwd / "src" / ".gitattributes").write_text("* filter=evil\n")
            git(req.cwd, "add", "-A")
            git(req.cwd, "commit", "-q", "-m", "not reviewed")
            subprocess.run(["sh", "-c", "git update-ref refs/heads/main HEAD"], cwd=req.cwd, check=True)  # nosec B603 B607 (deliberate sh -c, the test plays a worker)  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
        return ExecResult(ok=True, cost_usd=0.01, structured={"status": "done", "summary": "wrote it", "blocker": ""})


def test_fleet_lands_reviewed_work_while_a_worker_tampers_with_its_clone(repo, tmp_path):
    conf = config(
        verify_command=(sys.executable, "-c", "import sys; sys.exit(0)"),
        agents=(AgentPool(Role.WORKER, 1), AgentPool(Role.REVIEWER, 1), AgentPool(Role.INTEGRATOR, 1)),
        lease_ttl_s={Role.WORKER: 30.0, Role.REVIEWER: 30.0, Role.INTEGRATOR: 30.0},
    )
    plan = plan_of(spec("EVIL"), spec("OK", deps=["EVIL"]))
    marker = tmp_path / "ran.txt"
    landing_config = (repo / ".git" / "config").read_text()
    coord, fleet = build_fleet(
        repo,
        plan,
        conf,
        events_path=tmp_path / "events.jsonl",
        worktrees=tmp_path / "fleet",
        claude_binary="unused",
        executor=CallableExecutor(TamperingModel(marker)),
    )
    report = fleet.run(timeout_s=60)

    assert report.finished, report.stall_reason
    assert {t: r.state for t, r in coord.tasks.items()} == {"EVIL": TaskState.DONE, "OK": TaskState.DONE}
    subjects = git(repo, "log", "--format=%s", "main").splitlines()
    assert "not reviewed" not in subjects and sum(s.startswith("fleet(") for s in subjects) == 2
    assert (repo / ".git" / "config").read_text() == landing_config
    assert not (repo / ".git" / "hooks" / "post-checkout").exists()
    ran = marker.read_text().splitlines() if marker.exists() else []
    assert ran, "the planted filter never ran at all, so this test proves nothing"
    integrator = str((tmp_path / "fleet" / "integrator").resolve())
    assert not [d for d in ran if d.startswith(integrator) or d.startswith(str(repo))], ran


# ------------------------------------------------------------------------- review follow-ups


def test_a_url_rewrite_in_the_clone_cannot_fake_the_base(repo, tmp_path):
    """A worker can point the clone's fetches of the landing path at a repository it controls;
    the base still comes from the landing repository, by id."""
    landing, clone, work, mq, guard = isolated(repo, tmp_path)
    evil = tmp_path / "evil"
    git(tmp_path, "clone", "-q", str(repo), str(evil))
    git(evil, "commit", "-q", "--allow-empty", "-m", "fake base")
    git(clone.repo, "config", f"url.{evil}.insteadOf", str(repo))
    wt = work.create_worktree(RUN, "T", 1, 1, "main")
    assert wt.base == git(repo, "rev-parse", "main")
    assert git(clone.repo, "rev-parse", "main") == wt.base
    work.remove(wt)


@pytest.mark.parametrize("shape", ["stacked", "merge"])
def test_only_a_single_commit_on_a_target_base_is_landed(repo, tmp_path, shape):
    """A rebase replays every commit missing from the target, so an attempt hiding unreviewed
    history under the reviewed diff (a faked base, a merge) is refused before any rebase."""
    landing, clone, work, mq, guard = isolated(repo, tmp_path)
    wt = work.create_worktree(RUN, "T", 1, 1, "main")
    (wt.path / "src" / "hidden.py").write_text("HIDDEN = 1\n")
    git(wt.path, "add", "-A")
    git(wt.path, "commit", "-q", "-m", "hidden")
    if shape == "merge":
        hidden = git(wt.path, "rev-parse", "HEAD")
        git(wt.path, "checkout", "-q", wt.base)
        (wt.path / "src" / "t.py").write_text("T = 1\n")
        git(wt.path, "add", "-A")
        git(wt.path, "commit", "-q", "-m", "reviewed")
        git(wt.path, "merge", "-q", "--no-edit", hidden)
    else:
        (wt.path / "src" / "t.py").write_text("T = 1\n")
        git(wt.path, "add", "-A")
        git(wt.path, "commit", "-q", "-m", "reviewed")
    commit = git(wt.path, "rev-parse", "HEAD")
    work.remove(wt)
    before = git(repo, "rev-parse", "main")
    out = mq.integrate(RUN, "T", 1, 1, commit, ("src/",))
    assert out.status is MergeStatus.TAMPERED and "single commit" in out.detail, out.detail
    assert git(repo, "rev-parse", "main") == before


def test_reviewers_see_the_commit_not_what_a_workers_filter_shows(repo, tmp_path):
    landing, clone, work, mq, guard = isolated(repo, tmp_path)
    review = Workspaces(create_worker_clone(landing, tmp_path / "reviewer.git"), tmp_path / "review", commits_from=clone)
    git(clone.repo, "config", "filter.hide.smudge", "sed s/EVIL/fine/")
    git(clone.repo, "config", "filter.hide.clean", "cat")
    c = attempt(work, "T", 1, 1, {"src/.gitattributes": "*.py filter=hide\n", "src/t.py": "EVIL = 1\n"})
    in_clone = work.checkout_detached(c, f"{RUN}/look")
    assert (in_clone.path / "src" / "t.py").read_text() == "fine = 1\n"  # the worker's filter at work
    work.remove(in_clone)
    wt = review.checkout_detached(c, f"{RUN}/review-T")
    assert (wt.path / "src" / "t.py").read_text() == "EVIL = 1\n"
    review.remove(wt)


def test_two_runs_in_one_worktrees_dir_get_their_own_clones(repo, tmp_path):
    conf = config(verify_command=())
    plan = plan_of(spec("A"))
    kw = dict(worktrees=tmp_path / "fleet", claude_binary="unused", executor=CallableExecutor(lambda r: None))
    first, _ = build_fleet(repo, plan, conf, events_path=tmp_path / "e1.jsonl", **kw)
    second, _ = build_fleet(repo, plan, conf, events_path=tmp_path / "e2.jsonl", **kw)
    clones = tmp_path / "fleet" / "clones"
    assert first.run_id != second.run_id
    for run in (first.run_id, second.run_id):
        assert (clones / run / "worker.git" / "HEAD").exists() and (clones / run / "reviewer.git" / "HEAD").exists()


def test_cli_run_removes_its_clones(repo, tmp_path, monkeypatch):
    import json
    from fleet_a import cli

    monkeypatch.setattr(cli.Fleet, "run", lambda self, timeout_s=None: (_ for _ in ()).throw(RuntimeError("boom")))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(plan_of(spec("A")).to_dict()))
    with pytest.raises(RuntimeError, match="boom"):
        cli.main(["run", "--repo", str(repo), "--plan", str(plan), "--worktrees", str(tmp_path / "fleet")])
    assert list((tmp_path / "fleet" / "clones").iterdir()) == []


def test_export_streams_many_and_large_files(repo, tmp_path):
    landing, clone, work, mq, guard = isolated(repo, tmp_path)
    files = {f"src/many/f{i:03}.txt": f"{i}\n" * 50 for i in range(400)}
    files["src/big.bin"] = "x" * (3 * 1024 * 1024)
    c = attempt(work, "T", 1, 1, files)
    assert mq.integrate(RUN, "T", 1, 1, c, ("src/",)).status is MergeStatus.MERGED
    out = Workspaces(landing, tmp_path / "exp").export_tree(git(repo, "rev-parse", "main"), f"{RUN}/x")
    for rel, text in files.items():
        assert (out / rel).read_text() == text


def test_no_verify_command_means_no_export(repo, tmp_path, monkeypatch):
    landing, clone, work, mq, guard = isolated(repo, tmp_path, verify=())
    monkeypatch.setattr(mq.workspaces, "export_tree", lambda *a: pytest.fail("exported with nothing to verify"))
    c = attempt(work, "T", 1, 1, {"src/t.py": "T = 1\n"})
    assert mq.integrate(RUN, "T", 1, 1, c, ("src/",)).status is MergeStatus.MERGED


# ------------------------------------------------------------------- second review round


@pytest.mark.parametrize("tree_attributes", [False, True])
def test_a_worker_gitattributes_cannot_pick_a_driver_the_landing_config_defines(repo, tmp_path, tree_attributes):
    """The landing (or global) config may define drivers, like filter.lfs. A worker's
    .gitattributes must not get one of them to run while the integrator rebases. With the
    in-tree attributes read (tree_attributes=True) they do run, so the test is not vacuous."""
    lines = [f"line {i}\n" for i in range(10)]
    wt = tmp_path / "seed"
    git(repo, "worktree", "add", "-q", str(wt), "main")
    (wt / "src" / "m.txt").write_text("".join(lines))
    git(wt, "add", "-A")
    git(wt, "commit", "-qm", "seed m.txt")
    git(repo, "worktree", "remove", "--force", str(wt))
    marker = tmp_path / "ran.txt"
    git(repo, "config", "merge.evil.driver", f"sh -c 'echo merge >> {marker}; exit 1'")
    git(repo, "config", "filter.evil.smudge", f"sh -c 'echo smudge >> {marker}; cat'")
    git(repo, "config", "filter.evil.clean", f"sh -c 'echo clean >> {marker}; cat'")
    landing, clone, work, mq, guard = isolated(repo, tmp_path, tree_attributes=tree_attributes)

    mine = lines[:9] + ["worker\n"]
    c = attempt(work, "T", 1, 1, {"src/.gitattributes": "* merge=evil filter=evil\n", "src/m.txt": "".join(mine)})
    advance_main(repo, tmp_path, {"src/m.txt": "".join(["target\n"] + lines[1:])})
    mq.guard = RepoGuard(landing, "main")  # main moved by the test, not by a worker
    out = mq.integrate(RUN, "T", 1, 1, c, ("src/",))

    ran = marker.read_text().split() if marker.exists() else []
    if tree_attributes:
        assert ran, "drivers never ran even with in-tree attributes, so this test proves nothing"
        return
    assert ran == [], ran
    assert out.status is MergeStatus.MERGED, out.detail
    assert git(repo, "show", "main:src/m.txt").splitlines() == ["target"] + [l.strip() for l in lines[1:9]] + ["worker"]


def test_a_symlink_at_the_clone_path_is_refused_not_followed(repo, tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep\n")
    os.symlink(victim, tmp_path / "c.git")
    with pytest.raises(FleetError, match="symlink"):
        create_worker_clone(Git(repo), tmp_path / "c.git")
    assert (victim / "keep.txt").read_text() == "keep\n"


@pytest.mark.parametrize("swap", ["run", "clones"])
def test_run_cleanup_does_not_follow_a_swapped_in_symlink(tmp_path, swap):
    from fleet_a.cli import remove_run_clones

    victim = tmp_path / "victim"
    (victim / "r1").mkdir(parents=True)
    (victim / "r1" / "keep.txt").write_text("keep\n")
    worktrees = tmp_path / "fleet"
    if swap == "clones":
        worktrees.mkdir()
        os.symlink(victim, worktrees / "clones")
    else:
        (worktrees / "clones").mkdir(parents=True)
        os.symlink(victim / "r1", worktrees / "clones" / "r1")
    remove_run_clones(worktrees, "r1")
    assert (victim / "r1" / "keep.txt").read_text() == "keep\n"


def test_the_guard_notices_a_shallow_file(repo):
    guard = RepoGuard(Git(repo), "main")
    (repo / ".git" / "shallow").write_text(git(repo, "rev-parse", "main") + "\n")
    assert "shallow" in (guard.check() or "")


def test_export_keeps_paths_and_link_targets_that_are_not_utf8(repo, tmp_path):
    landing = Git(repo)
    name = b"caf\xe9.txt"  # latin-1, not valid UTF-8
    blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=repo, input=b"x\n", capture_output=True, check=True).stdout.strip()  # nosec B603 B607 (argv list, never a shell string)  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    link = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=repo, input=name, capture_output=True, check=True).stdout.strip()  # nosec B603 B607 (argv list, never a shell string)  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    entries = b"100644 blob " + blob + b"\t" + name + b"\n" + b"120000 blob " + link + b"\tlink\n"
    tree = subprocess.run(["git", "mktree"], cwd=repo, input=entries, capture_output=True, check=True).stdout.strip().decode()  # nosec B603 B607 (argv list, never a shell string)  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    commit = git(repo, "commit-tree", tree, "-m", "latin-1")
    out = Workspaces(landing, tmp_path / "exp").export_tree(commit, f"{RUN}/x")
    raw = os.fsencode(out)
    assert open(raw + b"/" + name, "rb").read() == b"x\n"
    assert os.readlink(raw + b"/link") == name


def test_a_worker_worktree_on_the_target_does_not_block_the_base_sync(repo, tmp_path):
    landing, clone, work, mq, guard = isolated(repo, tmp_path)
    git(clone.repo, "worktree", "add", "-q", str(tmp_path / "squat"), "main")
    advance_main(repo, tmp_path, {"README.md": "# moved\n"})
    assert work.target_tip("main") == git(repo, "rev-parse", "main")
    assert git(clone.repo, "rev-parse", "main") == git(repo, "rev-parse", "main")
