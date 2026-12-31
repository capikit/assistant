# AGENTS.md

For everyone who changes the code of **assistant**, people and AI agents. What is the same in every repository of the
family is in [the standard of capikit](https://github.com/capikit/.github/blob/main/STANDARD.md). Here:

- **It knows no program by name.** Names, prompts, tools and settings are given by who uses it. Package `llm` knows no
  database either: `Store` gives it plain values.
- **What only one program needs stays in that program.** What the tools do, what they may touch and what a person has to
  allow is the program's to decide, in `Host.Call`.
- Before 1.0.0 a name can change. The tools of capikit that use it are corrected together.
- **A command-line tool never sees the settings of the program.** Each command starts with an environment made by
  `Program.environ` or from a list of what it may have, and `Program.Build` refuses a program without a name.
  `TestCLIsRunWithoutTheProgramsSettings` runs all of them: a new one is in it by being in `Kinds`. The folders and the
  command to sign in are made of the name too: a change there loses the sign-ins people have.
- **A command-line tool has only the program's tools**: no shell, no files, no web.
- **A token of `MCP` works for one turn**: it reaches the tools of that `Plan` and no others, and ends with the turn. A
  change there keeps the tests of `mcp_test.go` that try the rest.
- **A provider is reached only by its official way**: its public API, or its own command line.
- **Connections to addresses that people choose go through `netguard`.**
- **A `Plan` crosses to another process as JSON.** What the loop needs to know is a value in it, never a function.
- What is saved in a conversation is read years later: `SummaryPart`, its `Meta` and the part of type `session` keep
  their form.
- Words for the model are behaviour. Change them alone, and say in the pull request with which models they were tried.
- An API key is never in an error or a log. What a provider answers is shown without the identifiers of the account.
- Tests use made-up servers and scripts (`llm/testdata`), never a real provider. Waits pass at once in `synctest`.
- The example of the README is `example_test.go`: change them together.
- Say in the pull request what somebody could try against the change.
- Nothing private in the code, the tests or the messages. No target of the Makefile deletes files.

`make build`, `make test`, `make cover` (the total coverage) and `make check` (all the checks).
