# CLAUDE.md

このリポジトリの作業規則は AGENTS.md にある。Claude Code はこれを読み込むこと。

@AGENTS.md

## Claude Code 固有の補足

- リード（Claude Opus 5.6）は `docs/08_agent_orchestration.md` に従い、`.claude/agents/` のワーカー定義（model: haiku）を Agent ツールで並列起動する。
- ワーカー起動時は原則 `isolation: "worktree"` と `run_in_background: true` を指定する。
- サブエージェントの最終報告はユーザーに直接は表示されない。リードは要点をユーザーに伝える。
