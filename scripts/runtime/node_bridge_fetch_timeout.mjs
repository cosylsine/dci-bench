import http from "node:http";

const INSTALLED = Symbol.for("dci.nodeBridgeFetchTimeoutInstalled");

function isLoopbackHost(hostname) {
	return (
		hostname === "127.0.0.1" ||
		hostname === "localhost" ||
		hostname === "::1" ||
		hostname === "[::1]"
	);
}

function normalizeHeaders(inputHeaders, initHeaders) {
	const headers = {};
	const apply = (source) => {
		if (!source) return;
		if (source instanceof Headers || (typeof source.forEach === "function" && Symbol.iterator in source)) {
			for (const [key, value] of source) {
				headers[String(key).toLowerCase()] = String(value);
			}
			return;
		}
		if (Array.isArray(source)) {
			for (const [key, value] of source) {
				headers[String(key).toLowerCase()] = String(value);
			}
			return;
		}
		if (typeof source === "object") {
			for (const [key, value] of Object.entries(source)) {
				if (value !== undefined) {
					headers[key.toLowerCase()] = String(value);
				}
			}
		}
	};
	apply(inputHeaders);
	apply(initHeaders);
	return headers;
}

function toBodyBuffer(body) {
	if (body === undefined || body === null) return Buffer.alloc(0);
	if (typeof body === "string") return Buffer.from(body, "utf8");
	if (Buffer.isBuffer(body)) return body;
	if (ArrayBuffer.isView(body)) {
		return Buffer.from(body.buffer, body.byteOffset, body.byteLength);
	}
	if (body instanceof ArrayBuffer) return Buffer.from(body);
	return null;
}

function abortReason(signal) {
	if (signal?.reason !== undefined) return signal.reason;
	const error = new Error("This operation was aborted");
	error.name = "AbortError";
	return error;
}

if (!globalThis[INSTALLED]) {
	const originalFetch = globalThis.fetch;

	async function bridgeAwareFetch(input, init) {
		const isRequest = typeof Request !== "undefined" && input instanceof Request;
		const urlStr = typeof input === "string" ? input : input instanceof URL ? input.href : input?.url;
		const method = (init?.method ?? (isRequest ? input.method : "GET")).toUpperCase();

		let parsedUrl;
		try {
			parsedUrl = new URL(urlStr);
		} catch {
			return originalFetch(input, init);
		}

		if (
			parsedUrl.protocol !== "http:" ||
			!isLoopbackHost(parsedUrl.hostname) ||
			method !== "POST" ||
			!parsedUrl.pathname.endsWith("/chat/completions")
		) {
			return originalFetch(input, init);
		}

		if (isRequest && init?.body === undefined && input.body !== null) {
			return originalFetch(input, init);
		}

		const rawBody = init?.body;
		const bodyBuffer = toBodyBuffer(rawBody);
		if (bodyBuffer === null) {
			return originalFetch(input, init);
		}

		const signal = init?.signal ?? (isRequest ? input.signal : undefined);
		if (signal?.aborted) {
			throw abortReason(signal);
		}

		const headers = normalizeHeaders(isRequest ? input.headers : undefined, init?.headers);
		if (!("content-length" in headers) && !("transfer-encoding" in headers)) {
			headers["content-length"] = String(bodyBuffer.byteLength);
		}

		return await new Promise((resolve, reject) => {
			let settled = false;
			let onAbort = null;

			const cleanup = () => {
				if (signal && onAbort) {
					signal.removeEventListener("abort", onAbort);
				}
			};

			const fail = (error) => {
				if (settled) return;
				settled = true;
				cleanup();
				reject(error);
			};

			const req = http.request(
				{
					hostname: parsedUrl.hostname.replace(/^\[|\]$/g, ""),
					port: parsedUrl.port ? Number(parsedUrl.port) : 80,
					path: `${parsedUrl.pathname}${parsedUrl.search}`,
					method: "POST",
					headers,
					timeout: 0,
				},
				(res) => {
					const chunks = [];
					res.on("data", (chunk) => chunks.push(chunk));
					res.on("end", () => {
						if (settled) return;
						settled = true;
						cleanup();
						const responseHeaders = new Headers();
						for (const [key, value] of Object.entries(res.headers)) {
							if (value === undefined) continue;
							if (Array.isArray(value)) {
								for (const item of value) responseHeaders.append(key, item);
							} else {
								responseHeaders.set(key, value);
							}
						}
						const status = res.statusCode ?? 500;
						const responseBody =
							status === 204 || status === 205 || status === 304 ? null : Buffer.concat(chunks);
						resolve(
							new Response(responseBody, {
								status,
								statusText: res.statusMessage ?? "",
								headers: responseHeaders,
							}),
						);
					});
					res.on("error", (err) => {
						if (signal?.aborted) {
							fail(abortReason(signal));
							return;
						}
						fail(
							new Error(
								`bridge http error (${err.code ?? err.name ?? "ERR"}): ${err.message}`,
								{ cause: err },
							),
						);
					});
					res.on("close", () => {
						if (!settled && !res.complete) {
							if (signal?.aborted) {
								fail(abortReason(signal));
							} else {
								fail(new Error("bridge http error (ECONNRESET): response stream closed prematurely"));
							}
						}
					});
				},
			);

			req.setTimeout(0);
			req.on("socket", (socket) => socket.setTimeout(0));
			req.on("error", (err) => {
				if (signal?.aborted) {
					fail(abortReason(signal));
					return;
				}
				fail(
					new Error(
						`bridge http error (${err.code ?? err.name ?? "ERR"}): ${err.message}`,
						{ cause: err },
					),
				);
			});

			if (signal) {
				onAbort = () => {
					const reason = abortReason(signal);
					req.destroy(reason instanceof Error ? reason : new Error(String(reason)));
					fail(reason);
				};
				signal.addEventListener("abort", onAbort, { once: true });
			}

			req.end(bodyBuffer);
		});
	}

	globalThis.fetch = bridgeAwareFetch;
	globalThis[INSTALLED] = true;
}
