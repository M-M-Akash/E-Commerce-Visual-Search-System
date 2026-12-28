import { beforeEach, expect, test, vi } from "vitest";
import { listProducts, logIn, sendToStorage } from "./api";
import { getToken, setToken, whenSessionEnds } from "./session";

const answer = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });
const fetchMock = vi.fn<typeof fetch>();
const ended = vi.fn();

beforeEach(() => {
  const stored = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => void stored.set(key, value),
    removeItem: (key: string) => void stored.delete(key),
  });
  vi.stubGlobal("fetch", fetchMock.mockReset());
  whenSessionEnds(ended.mockReset());
});

test("logs in with a form and sends the token from then on", async () => {
  fetchMock.mockResolvedValueOnce(answer(200, { access_token: "abc" }));
  await logIn("kim@example.com", "secret & more");
  const [url, login] = fetchMock.mock.calls[0];
  expect(url).toBe("/vendors/token");
  expect(String(login!.body)).toBe("username=kim%40example.com&password=secret+%26+more");

  fetchMock.mockResolvedValueOnce(answer(200, { items: [], total: 0 }));
  await listProducts(0);
  expect(new Headers(fetchMock.mock.calls[1][1]!.headers).get("authorization")).toBe("Bearer abc");
});

test("a wrong password is an error, not an ended session", async () => {
  fetchMock.mockResolvedValueOnce(answer(401, { detail: "Wrong email or password" }));
  await expect(logIn("kim@example.com", "no")).rejects.toThrow("Wrong email or password");
  expect(ended).not.toHaveBeenCalled();
});

test("a refused token ends the session once, and never a newer one", async () => {
  setToken("old");
  fetchMock.mockImplementation(async () => answer(401, { detail: "Invalid or expired token" }));
  await Promise.allSettled([listProducts(0), listProducts(50)]);
  expect(ended).toHaveBeenCalledTimes(1);
  expect(getToken()).toBeNull();

  setToken("old");
  const late = listProducts(0);
  setToken("new");
  await late.catch(() => {});
  expect(getToken()).toBe("new");
  expect(ended).toHaveBeenCalledTimes(1);
});

test("never sends the token to S3", async () => {
  setToken("abc");
  const headers = vi.fn();
  vi.stubGlobal("location", { origin: "http://localhost" });
  vi.stubGlobal("XMLHttpRequest", class {
    upload = {}; status = 204; onload = () => {};
    setRequestHeader = headers; open() {}
    send() { this.onload(); }
  });
  await sendToStorage({ url: "https://s3", fields: { key: "k" } }, new File(["x"], "x.jpg"), () => {});
  expect(headers).not.toHaveBeenCalled();
});
