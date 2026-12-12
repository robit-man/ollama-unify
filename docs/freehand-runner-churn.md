# Freehand runner churn on December 10, 2026

Freehand shared a two-slot Qwen4 runner with other clients. It was sending a conversation of roughly 332,000 tokens through the broker's OpenAI-compatible endpoint. The runner allocated 1,048,576 tokens per slot.

Between 9:35 and 10:03 PM PST, the broker logged eight Qwen4 process stops after request cancellation. At 10:03 PM, Freehand completed turn 1570 in 250 seconds. Ollama spent 223 seconds processing the 331,847-token prompt. The broker stopped lane 227 immediately after that response and began loading lane 228. Its queue had 12 requests during the replacement. Artex was also using this runner. Some cancellation records lack client attribution.

## Root cause

An ordinary request's downstream disconnect closed the broker's exact upstream socket immediately. It also marked the entire managed runner as retiring. Closing that socket removed the broker's ability to observe a normal backend response terminator. Even when another request was healthy, the cancelled request kept its accounting, the runner refused new work, and the watchdog stopped the process group once its other requests finished. A replacement runner then had to rebuild Freehand's prompt cache from the beginning. Cancellation and process teardown were applied to an ordinary client disconnect even when Ollama was able to finish the request normally.

## Fix and verification

When a client drops an ordinary request already sent to a managed runner, the broker continues reading the upstream response and discards undeliverable bytes. The request keeps its slot until the backend response completes. Other requests can use the other slots. The upstream drain has a fixed deadline measured from disconnect, using `OLLAMA_UNIFY_REQUEST_ACTIVITY_TTL`. A stalled backend or an incomplete response still uses guarded cancellation and process teardown. A client that disconnects before dispatch releases its request without retiring the runner.

The regression exercises a dropped native request before response headers and a dropped OpenAI-compatible request during streaming. In both cases another client completes on the original runner, the abandoned slot is released, and the process remains resident. Deadline and transport tests cover a drain that exceeds its bound, expiry of a logical request, and incomplete transport responses.

After the broker reload at 10:17 PM PST, a live OpenAI streaming probe reset its client connection after the first event. The broker recorded the disconnect, drained the backend response and released the slot. Lane 237 stayed ready with 1,048,576 tokens per slot and recorded zero cancellations and zero forced lane stops during the check.

The backend deadline also caused churn during a healthy cold prefill. Under contention, one try reached 262,926 of 333,459 prompt tokens at about 970 tokens per second before Freehand timed out. A full prefill at that rate takes about 344 seconds. A later try reached the broker's 300-second inactivity deadline while Ollama was still evaluating the prompt, and the watchdog stopped lane 237. This host uses `OLLAMA_UNIFY_REQUEST_ACTIVITY_TTL=0` so the backend transport can finish a slow prefill and keep the prompt cache. Logical request replay expiry, backend transport failures and incomplete HTTP responses still follow their existing cleanup paths.

Freehand subsequently reused its cached prefix on lane 238. The runner evaluated only 125 new tokens for a 333,793-token prompt. After the 10:29 PM PST reload, broker status confirmed both the activity deadline and the ordinary managed drain deadline were disabled. A live stream reset then left lane 238 ready with zero forced stops, and the next chat returned HTTP 200 on that same runner.

## One-hour follow-up

From 10:34 to 11:34 PM PST, Freehand completed 25 model calls and retried once after its own 300-second timeout. The broker handled 34 downstream disconnects with zero cancellation-triggered runner stops. A monitor restart left a brief sampling gap. The request trace and broker journal cover that interval.

At 11:07 and 11:09 PM, fixed GPU lease acquisitions reclaimed warm Qwen4 runners while Freehand was idle. The replacement processed a 347,516-token cold prompt in 535.8 seconds. The broker drained the original response after Freehand's timeout, and Freehand's retry evaluated just four new prompt tokens on that same runner.

Qwen4's two-slot, full-context runner reserved 61,992 MiB under the default measured margin. The 8,500, 6,200 and 5,600 MiB external commitments put the total above GPU 2's 81,143 MiB usable ceiling. The host now sets Qwen4's measured percentage to 105, plus the existing 2,048 MiB margin. The broker uses observed process-group VRAM and the learned measurement to apply the new reservation during hot reload. The lower reservation still covers the measured runner and the previously conflicting commitments.

## Prompt cache eviction on a warm runner

Lane 242 loaded and became ready in 13.4 seconds. It stayed resident while Freehand and another client shared the two slots. At 11:27:25 PM, Ollama's 8,192 MiB host prompt cache evicted Freehand's 5,253 MiB saved entry to make room for another prompt. The next Freehand request evaluated all 350,378 tokens in 384.5 seconds on the same runner. After that rebuild, a retry evaluated four tokens and the following turn evaluated 2,504 of 352,994 tokens. A loaded model and its evictable prompt state have separate lifecycles.

The broker supports a per-model host prompt cache ceiling for newly started managed GPU runners. A 24,576 MiB ceiling for Qwen4 provides room for the observed shared working set. The current runner keeps its startup ceiling until normal replacement, so applying this setting does not discard its live cache.

At 11:44 PM, a broker reload adopted the original Qwen4 process with both full-context slots. The measured allocation was 54,558 MiB, and the new reservation was 59,334 MiB. With the previously conflicting leases, the total comes to 79,634 MiB against an 81,143 MiB ceiling. The first Freehand call after reload completed in 26.7 seconds and evaluated 89 new prompt tokens. An isolated CPU run of the installed Ollama binary confirmed that a newly started llama-server used the configured 24,576 MiB host cache ceiling.

The adopted runner still had its original 8,192 MiB cache. At 11:49:59 PM, it evicted Freehand's 355,868-token saved entry while both inference slots were busy. Freehand's pending call had already spent about 3½ minutes waiting for a slot when it began rebuilding its full 356,053-token prompt. Freehand reached its own five-minute read timeout, and the broker kept the original upstream prefill running on the same process. The prefill took 258.7 seconds. At 11:55:57 PM, the retry completed on that runner after evaluating four new prompt tokens.

## Live cache rollout on December 11

At 12:08 AM PST, the original runner's cache evicted Freehand's saved prompt again. An explicit unload through the broker put lane 242 into retirement at 12:10 AM and let its in-flight request finish. Freehand received the response at 12:13:26 AM. The old process exited normally, and lane 247 became ready at 12:13:40 AM with two 1,048,576-token slots. Its Ollama startup log confirmed a 24,576 MiB prompt cache. Broker status recorded zero forced runner stops.

Freehand's local settings and the saved session now allow 900 seconds without response data at the next start or resume. The already running client loaded its earlier 300-second setting at startup.

The first Freehand prefill on lane 247 evaluated 358,920 tokens once. After the running client timed out, the broker continued reading the original request. Its retry restored the saved prefix and evaluated four new tokens. At 12:24:16 AM, the live cache reached 8,334 MiB and still held Freehand's 358,993-token prefix. Freehand's next distinct turn evaluated only 309 of 359,302 prompt tokens in 0.89 seconds and completed in 51.9 seconds, most of which it spent in the queue.

## Queue expiry and abandoned generation on December 11

Freehand's call trace reported retryable HTTP 503 with reason code queue_admission_timeout. The broker's
ordinary admission deadline reused the 300-second drain timer. Both slots were occupied and the queue grew
past 20 requests, so timed-out clients kept rejoining the queue.

One tracked request had already disconnected. Its native slot was approaching 245,000 generated tokens after
roughly 96 minutes, with a backend prediction budget of 10,485,760. The installed Ollama runner derives that
budget from ten times the resident context for open-ended generation. Disabling backend inactivity expiry
had also removed the time bound for ordinary disconnected drains. This allowed an abandoned decode to hold
a slot while the runner and the other slot remained functional.

The host now waits indefinitely for connected admission. A verified managed Ollama transport can cancel
ordinary detached requests when native output confirms decoding. Prefill progress alone leaves the request
running. The host also sets 32,768 as the default for Qwen4 requests that omit a native prediction budget.
Caller-supplied prediction options stay authoritative. Both hot reloads kept lane-280 and llama-server PID
3592481, with 1,048,576 context tokens in each slot. The reloads reopened client connections and cleared the
abandoned generation. The installed breaker acts on an individual HTTP stream.

The OpenAI chat bridge also reports an incomplete upstream stream as an error. A clean socket EOF without
Ollama's done record cannot establish that the last generated sentence is complete.

### Idle expiry during benchmark polling

At 10:40 PM PST, the broker stopped lane-280 with reason `idle timeout` after 329 seconds idle.
Freehand was running a benchmark poll in a shell and had no inference pending. The stop dropped the
loaded weights and saved prompt cache. Turn-level keep-alive could not prevent the broker's separate
five-minute lane idle timer.

The host now uses a zero idle timeout for Qwen4 through `OLLAMA_UNIFY_POOL_IDLE_TIMEOUT_BY_MODEL`.
This keeps its loaded lane through tool work and sleeps. The broker can still reclaim capacity when
needed by an admitted workload or retire a lane on an explicit unload.

This workstation keeps the Freehand admission and residency overrides in
`/etc/ollama-unify/freehand-residency.env`, loaded by the broker's systemd drop-in. Keeping them outside
the generated service environment preserves the overrides when the installer rewrites that file.
