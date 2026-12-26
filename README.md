# PR Review Agent

An AI agent that helps coding mentors review student pull requests. It reads the changed files from GitHub, compares them with the assignment, and returns a score, strengths, issues and suggestions.

I built it around HackYourFuture assignments, which are handed in as pull requests.

![Review result page, shown with sample data](screenshot.png)

*Sample data*

## What it does

1. Takes a pull request link and, if you have one, a link to the assignment page
2. Reads the changed code files through the GitHub API
3. Asks an OpenAI model to judge the code against **the assignment first**, and general best practice second
4. Shows progress live in the browser, then the full review

From the command line it can also post the review as a comment on the pull request. It asks for confirmation first. The web page never posts anything.

## Stack

Python, Flask, OpenAI API, PyGithub, Server-Sent Events, Tailwind CSS, pytest, GitHub Actions

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env      # add your GitHub token and OpenAI key
python app.py             # web page on http://localhost:5000
python agent.py           # command line
```

For public repositories, a GitHub token with read-only access is enough. Posting a comment needs write access to pull requests.

## Test it

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use fake GitHub and OpenAI clients, so they need no keys and cost nothing.

## Design choices

- **The assignment decides the score.** If the task says "use `console.log`", using it is correct. General advice is listed separately and does not lower the score.
- **Structured output.** The model answers in JSON, so the result can be shown and checked field by field.
- **Outside text is not trusted.** Code, PR text and model output are escaped in the page, and assignment links to internal addresses are blocked.

## Limits

- A mentor should always read the review before a student sees it.
- "Traced test cases" are worked through by the model. The student's code is never executed.
- The AI-usage check is only a hint. It can be wrong and must not be used as proof.
- There is no login, so run it locally or behind access control.
