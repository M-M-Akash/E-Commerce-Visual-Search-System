import { useEffect, useState, type FormEvent } from "react";
import { getMe, logIn, signUp, type Vendor } from "./api";
import { ProductsPage } from "./ProductsPage";
import { clearToken, getToken, whenSessionEnds } from "./session";

/** The products page for a logged-in vendor, or a form to log in or sign up. */
export function Account() {
  const [vendor, setVendor] = useState<Vendor | null>(null);
  const [loading, setLoading] = useState(getToken() !== null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    whenSessionEnds(() => {
      setVendor(null);
      setNotice("Your session has ended. Log in again.");
    });
    if (!getToken()) return;
    getMe()
      .then(setVendor, (failure: Error) => getToken() && setNotice(failure.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return null;
  if (!vendor)
    return <LogIn notice={notice} onLoggedIn={(next) => { setNotice(null); setVendor(next); }} />;
  return (
    <ProductsPage
      key={vendor.id}
      vendor={vendor}
      onLogOut={() => { clearToken(); setVendor(null); }}
    />
  );
}

function LogIn({ notice, onLoggedIn }: { notice: string | null; onLoggedIn: (vendor: Vendor) => void }) {
  const [isNew, setIsNew] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const [email, password] = [String(form.get("email")), String(form.get("password"))];
    setBusy(true);
    setError(null);
    try {
      if (isNew) await signUp(String(form.get("name")), email, password);
      setIsNew(false); // the account exists now, even if logging in fails
      await logIn(email, password);
      onLoggedIn(await getMe());
    } catch (failure) {
      setError((failure as Error).message);
      setBusy(false);
    }
  };

  return (
    <main className="account">
      <h1>{isNew ? "Sign up" : "Log in"}</h1>
      <p className="status">Add your shop's products so buyers can find them with a photo.</p>
      {(error ?? notice) && <p className="error" role="alert">{error ?? notice}</p>}
      <form className="log-in" onSubmit={submit}>
        {isNew && (
          <label className="field">
            Shop name
            <input name="name" autoComplete="organization" required maxLength={200} />
          </label>
        )}
        <label className="field">
          Email
          <input name="email" type="email" autoComplete="username" required />
        </label>
        <label className="field">
          Password
          <input
            name="password" type="password" required maxLength={128}
            minLength={isNew ? 8 : undefined} autoComplete={isNew ? "new-password" : "current-password"}
          />
          {isNew && <span className="note">At least 8 characters. It can't be reset yet, so keep it safe.</span>}
        </label>
        <button className="pick" disabled={busy}>{isNew ? "Sign up" : "Log in"}</button>
      </form>
      <p className="note">
        {isNew ? "Already have an account? " : "New here? "}
        <button className="text" onClick={() => { setIsNew(!isNew); setError(null); }}>
          {isNew ? "Log in" : "Sign up"}
        </button>
      </p>
    </main>
  );
}
