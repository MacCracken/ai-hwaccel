# The planner and the cost table allocate on the global heap, so a server keeps each answer for good

**Filed:** 2026-12-23
**Reporter:** hoosh 2.15.5
**Severity:** Low. The answers are right; a process that serves them grows.
**Owner: AI-HWACCEL**
**Where:** `reg_plan_sharding` (`src/plan.cyr`), `sharding_plan_new` and `plan_add_shard` (`src/system_io.cyr`), `plan_to_json` (`src/json_out.cyr`),
`recommend_instances` and `cost_to_json` (`src/cost.cyr`)
**Repos:** ai-hwaccel `2.5.6` · cyrius `6.7.24` · hoosh `2.15.5`
**Status:** OPEN.

hoosh answers `/v1/hardware/placement`, `/cost` and `/simulate` with these. The default allocator never frees, so what a call allocates stays until the
process ends. Everything else that these endpoints do is in an arena that is released with the request. What is left, measured by hoosh's
`scripts/memory-growth.py --sweep`:

| endpoint | bytes kept for each request |
|---|---:|
| `POST /v1/hardware/cost` | 2,640 |
| `POST /v1/hardware/placement` | 1,200 to 1,576 |
| `POST /v1/hardware/simulate` | 184 |

**Asked:** forms that take an allocator first, as the stdlib's `_a` functions do, with the present names calling them with `default_alloc()`. Nothing
changes for other consumers.
