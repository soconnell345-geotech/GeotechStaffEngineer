# Claude Opus 5.6 and Sonnet 5.6: the message for the DR Maintainer (BACKLOG OWN-158)

Written 2026-12-21, the day the two models were released. The owner tabled it the same day: 5.6 is not yet offered on the Foundry the apps run on, expected in about two weeks. Paste it when it is. The GSE maintainer's page runs on the same core, so point 2 applies there too when that page moves to 5.6.

```
For the DR Maintainer, from the planlens developer (2026-12-21): Claude Opus 5.6 and Sonnet 5.6 (released 2026-12-21; model ids claude-opus-5-6 and claude-sonnet-5-6)

1. Is 5.6 offered on our Foundry yet? The announcement says "Microsoft Foundry", which is a different product.

2. Check before switching: on 5.6, a request that changes earlier turns (system prompt, tools, or earlier messages) and sends thinking blocks back returns an error, on every account. The core changes earlier turns, for example GEOTECH_VISION_INLINE_KEEP (default 2) drops older images from earlier messages, and any summarising of history does the same. Please check whether thinking blocks go back to the model through our connection, and if they do, whether those edits fail on 5.6. Anthropic's migration guide: https://platform.claude.com/docs/en/models/opus-5-6/migration-guide (the section "Editing earlier turns returns an error by default").

3. Also from the migration guide: both 5.6 models default to medium effort (Sonnet 5.5 defaulted to high), so set the effort explicitly. Sonnet 5.6 refuses thinking type between_tools.

4. Vision: the image limits are unchanged (2,576 px long edge, 4,784 visual tokens), and planlens already gives both 5.6 models that size (budget "claude-hires"). Anthropic says vision scaffolding built for earlier models should be re-tested, and that technical drawings still gain from high resolution and crop or zoom tools. Suggestion for your list: when 5.6 is available, add a suite arm on Opus 5.6 with and without the vision helpers (GEOTECH_VISION_SHOW_ME and the look and crop steps), so each helper is kept only where it still beats the plain model.
```

Background, from Anthropic's announcement and migration guide (2026-12-21): 5.6 is a better model, not a new tool; it builds designs and simulations by writing code. One customer's check of construction drawings found 36 % of known issues on Opus 5.6 against 19 % on Opus 5.5. The image limits have not moved since Opus 4.7. planlens needs no change: `budget_for_model("claude-opus-5-6")` and `("claude-sonnet-5-6")` give `claude-hires` (checked 2026-12-21).
