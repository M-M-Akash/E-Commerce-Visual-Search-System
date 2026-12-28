// The vendor's login token. In localStorage, so a reload or a second tab stays logged in.

const KEY = "vendor-token";
let onEnd = () => {};

export const getToken = () => localStorage.getItem(KEY);
export const setToken = (token: string) => localStorage.setItem(KEY, token);
export const clearToken = () => localStorage.removeItem(KEY);

/** Called when the server no longer accepts the token. */
export const whenSessionEnds = (callback: () => void) => void (onEnd = callback);

/** `token` is the one that was refused: a late answer must not end a newer session. */
export function endSession(token: string) {
  if (getToken() !== token) return;
  clearToken();
  onEnd();
}
