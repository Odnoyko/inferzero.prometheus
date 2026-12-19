# The web interface (new look)

A redesign of `webui/index.html` that keeps every feature of the old page and changes how it looks and is laid out.
Desktop (wider than 760 px) gets the new layout; the phone layout of the old page stays, with a few fixes.

![Chat](img/ui-chat.png)

## What changed

- **Layout:** a sidebar (brand, New chat, project, search, Chats / Transcripts / Files, the conversation list) and
  the chat as a rounded "island" next to it. Settings is a page with a section menu instead of a side panel.
- **Engine card** (bottom of the sidebar): the loaded model, its mode, GPU memory, context, and what it is doing now,
  for every client (the web chat, OpenCode, scripts), not only this page.
- **Thinking block:** a quiet card with a breathing edge and a timer while the model thinks ("Thinking · 12 s"),
  neutral once the answer starts ("Thought for 41 s"). No gradient.
- **Files and tools:** a tool call is a plain card; a file the model wrote is one row with its name, kind and size and
  a Download button.
- **Approvals:** commands that wait for Allow once / Deny line up in a bar above the message box, one row each, the
  first with the buttons; "Allow all" when several wait.
- **Terminal:** its own island next to the chat, the dark console inside the card (on tablets it floats over the chat).
- **Statistics, Benchmarks** (Settings): see below. They need the router endpoints in [stack-api.md](stack-api.md);
  without them these two pages say so and the rest of the page works as before.

![Terminal and approvals](img/ui-terminal-approvals.png)

| Statistics | Benchmarks |
|---|---|
| ![Statistics](img/ui-statistics.png) | ![Benchmarks](img/ui-benchmarks-model.png) |

![Benchmark report](img/ui-benchmark-report.png)

The icon of the tab and of the installed app is the concentric-rings glyph (`/icon.svg` in `tools/server.cpp`, and
inline in the page).
