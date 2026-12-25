# The planner and the cost table allocate on the global heap, so a server keeps each answer for good

**Filed:** 2026-12-23
**Reporter:** hoosh 2.15.5
**Severity:** Low. The answers are right; a process that serves them grows.
**Owner: AI-HWACCEL**
**Where:** `reg_plan_sharding` (`src/plan.cyr`), `sharding_plan_new` and `plan_add_shard` (`src/system_io.cyr`), `plan_to_json` (`src/json_out.cyr`),
`recommend_instances` and `cost_to_json` (`src/cost.cyr`)
**Repos:** ai-hwaccel `2.5.6` · cyrius `6.7.24` · hoosh `2.15.5`
**Status:** FIXED in ai-hwaccel 2.5.7. Archived.

> **The new forms**, allocator first; each old name calls its new form with
> `default_alloc()`:
>
> | old | new | when the allocator is out of room |
> |---|---|---|
> | `reg_plan_sharding(r, params, quant)` | `reg_plan_sharding_a(a, r, params, quant)` | 0 |
> | `sharding_plan_new(strategy, count)` | `sharding_plan_new_a(a, strategy, count)` | 0 |
> | `model_shard_new(...)` | `model_shard_new_a(a, ...)` | 0 |
> | `plan_add_shard(sp, ms)` | `plan_add_shard_a(a, sp, ms)` | -1, plan unchanged |
> | `recommend_instances(...)` | `recommend_instances_a(a, ...)` | 0 |
> | `recommend_instances_from(...)` | `recommend_instances_from_a(a, ...)` | 0 |
> | `cost_to_json(...)` | `cost_to_json_a(a, ...)` | 0 |
> | `data_file_path(rel)` | `data_file_path_a(a, rel)` | 0 |
>
> **`plan_to_json(sb, sp)` needs no new form.** It writes into the caller's
> builder, which grows from the allocator that made it
> (`str_builder_new_a(a)`) since cyrius 6.7.21. On an older cyrius a builder's
> growth still comes from the default heap.
>
> A result of 0 means "no room" and never a shorter plan, a CPU fallback or an
> empty recommendation list. Growing the builder itself is the exception: the
> stdlib's plain appenders end the process when an allocator refuses, as they
> always have.
>
> **Checked** by tests that run every planner branch and the cost table from an
> arena and assert that the default heap does not grow by a byte. The pricing
> rows, read from the file once, stay on the default heap. hoosh's own
> `memory-growth.py` has not been run against this: hoosh has to call the new
> names first.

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
