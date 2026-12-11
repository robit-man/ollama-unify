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
