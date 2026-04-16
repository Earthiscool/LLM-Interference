// Next.js 15.3 passes --localstorage-file to Node.js to provide Web Storage APIs
// on the server, but without a valid file path the resulting localStorage object
// exists but has no methods — causing "localStorage.getItem is not a function".
// This instrumentation hook runs before any rendering and patches the broken mock.
export function register() {
  if (
    typeof localStorage !== "undefined" &&
    typeof localStorage.getItem !== "function"
  ) {
    // localStorage is a sealed Proxy — replace the global entirely
    (global as any).localStorage = {
      getItem: () => null,
      setItem: () => {},
      removeItem: () => {},
      clear: () => {},
      key: () => null,
      length: 0,
    };
  }
}
