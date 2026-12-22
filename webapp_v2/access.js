(() => {
  const title = document.getElementById('access-title');
  const status = document.getElementById('access-status');
  const signIn = document.getElementById('access-signin');
  const back = document.getElementById('access-return');
  const safeHash = /^#\/landscape-index(?:\?(?:image=\d+|upload=[0-9a-f]{32}))?$/;
  try {
    const saved = sessionStorage.getItem('landscape-index:return');
    if (saved && safeHash.test(saved)) back.href = '/' + saved;
  } catch (_) { /* The fallback link still returns to the Index. */ }

  async function checkAccess() {
    let response;
    try {
      response = await fetch('/api/session?check=1', {
        credentials: 'same-origin', cache: 'no-store', redirect: 'manual',
        headers: { 'X-Requested-With': 'XMLHttpRequest' },
      });
    } catch (_) {
      response = null;
    }
    if (response?.ok && response.headers.get('Content-Type')?.includes('application/json')) {
      try {
        if ((await response.json()).authenticated === true) {
          title.textContent = 'Your school-email access is active.';
          status.textContent = 'You can return to the Landscape Index and continue photo analysis.';
          signIn.hidden = true;
          return;
        }
      } catch (_) { /* An unreadable response is not proof of access. */ }
    }
    // A signed-out browser receives either Access's 401 or an opaque login
    // redirect. Only make this automatic once; a failed return cannot loop.
    if (!new URLSearchParams(location.search).has('verified')) {
      location.replace('/api/session');
      return;
    }
    title.textContent = 'Sign-in could not be confirmed.';
    status.textContent = 'Open school-email sign-in again. If it returns here without confirming access, check that you used a USI or ETH email address.';
  }
  checkAccess();
})();
