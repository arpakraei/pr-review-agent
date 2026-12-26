import json
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

import app as web
from agent import PRReviewAgent

FEEDBACK = {
    "overall_score": 80, "decision": "REQUEST_CHANGES", "summary": "Good start",
    "strengths": ["Clear names"], "detailed_feedback": "Add null handling.",
    "issues": [{"severity": "major", "file": "sort.js", "line": 3,
                "description": "No null check", "suggestion": "Return early"}],
}


@pytest.fixture
def agent():
    a = PRReviewAgent.__new__(PRReviewAgent)  # skip the real GitHub and OpenAI clients
    a.github, a.openai_client = MagicMock(), MagicMock()
    return a


def test_reads_owner_repo_and_number_from_url(agent):
    assert agent.extract_pr_info("https://github.com/o/r/pull/12/") == ("o", "r", 12)


def test_rejects_a_link_that_is_not_a_pull_request(agent):
    with pytest.raises(ValueError):
        agent.extract_pr_info("https://github.com/o/r/issues/12")


def test_only_code_files_are_reviewed(agent):
    files = [NS(filename=n, additions=1, deletions=0, changes=1) for n in ("a.js", "b.png")]
    repo = agent.github.get_repo.return_value
    repo.get_pull.return_value.get_files.return_value = files
    repo.get_contents.return_value.decoded_content = b"let x = 1"
    data = agent.get_pr_files("https://github.com/o/r/pull/1")
    assert [f["filename"] for f in data["files"]] == ["a.js"]


def test_assignment_and_code_reach_the_model(agent):
    create = agent.openai_client.chat.completions.create
    create.return_value.choices = [NS(message=NS(content=json.dumps(FEEDBACK)))]
    pr = {"pr_title": "t", "author": "a", "pr_description": "d",
          "files": [{"filename": "a.js", "additions": 1, "deletions": 0, "content": "let x = 1"}]}
    assert agent.analyze_with_openai(pr, "Use bubble sort") == FEEDBACK
    prompt = create.call_args.kwargs["messages"][1]["content"]
    assert "Use bubble sort" in prompt and "let x = 1" in prompt


def test_comment_shows_score_and_issue(agent):
    text = agent.format_feedback_comment(FEEDBACK)
    assert "80/100" in text and "`sort.js` (line 3)" in text


def test_dry_run_never_posts(agent):
    pr = MagicMock()
    assert agent.post_review_to_github(pr, FEEDBACK, dry_run=True)
    pr.create_issue_comment.assert_not_called()


@pytest.mark.parametrize("url", ["", "https://example.com/pull/1", "https://github.com/o/r"])
def test_api_rejects_bad_links(url):
    assert web.app.test_client().post("/api/review", json={"pr_url": url}).status_code == 400


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://10.0.0.5/", "http://169.254.169.254/", "file:///etc/passwd"])
def test_internal_addresses_are_blocked(url):
    assert not web.is_public_url(url)


def test_progress_stream_ends_after_done():
    web.progress_queues["x"] = web.queue.Queue()
    web.log_progress("x", "info", "working")
    web.log_progress("x", "DONE", "")
    body = web.app.test_client().get("/api/progress/x").get_data(as_text=True)
    assert "working" in body and "DONE" not in body and "x" not in web.progress_queues
