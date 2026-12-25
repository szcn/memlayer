Compaction instruction (memory layer): keep the summary short. Decisions, file paths and past details are stored in the memory layer (the observation and reflection files) and are given back to the session right after the compaction; do not repeat them at length in the summary. Write the summary in the language the conversation is in.

Always keep in the summary:
1. Current task: exactly what was being done, in which file / branch (branch name, worktree path and the last commit sha, character for character).
2. Next step: the next concrete step, and what it waits for if anything (an approval, a test result, another session).
3. The user's explicit decisions and prohibitions in this session, and the questions not answered yet (word for word).
4. Unfinished changes: which files were edited but not yet tested / committed.
5. Background work that is running, watchers (Monitor), timers, and their ids.

Never write secrets (passwords, keys, tokens) into the summary.
