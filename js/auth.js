/**
 * auth.js
 * Handles login, logout, and auth state for KidneyXAI
 * Uses localStorage so auth persists across local file navigation
 */

'use strict';

/* ── LOGIN ── */
function doLogin() {
  const u   = (document.getElementById('username')?.value || '').trim();
  const p   = (document.getElementById('password')?.value || '').trim();
  const btn = document.getElementById('loginBtn');
  const err = document.getElementById('errorMsg');
  const suc = document.getElementById('successMsg');

  // Hide previous messages
  if (err) { err.style.display = 'none'; err.textContent = ''; }
  if (suc) { suc.style.display = 'none'; }

  // Basic validation
  if (!u || !p) {
    showError('Please enter both username and password.');
    return;
  }

  // Loading state
  setBtnLoading(btn, true);

  setTimeout(() => {
    const validUsers = [
      { username: 'doctor',               password: 'kidney123', name: 'Dr. Gayathri Dili', role: 'Nephrologist' },
      { username: 'doctor@hospital.com',  password: 'kidney123', name: 'Dr. Gayathri Dili', role: 'Nephrologist' },
      { username: 'admin',                password: 'admin123',  name: 'Admin User',         role: 'System Admin' },
    ];

    const matched = validUsers.find(
      usr => usr.username.toLowerCase() === u.toLowerCase() && usr.password === p
    );

    if (matched) {
      // Save auth to localStorage
      localStorage.setItem('xai_logged_in', 'true');
      localStorage.setItem('xai_user', JSON.stringify({
        name:      matched.name,
        role:      matched.role,
        loginTime: new Date().toISOString(),
      }));

      // Show success briefly, then redirect
      if (suc) {
        suc.textContent = `Welcome, ${matched.name}! Redirecting...`;
        suc.style.display = 'block';
      }
      setTimeout(() => { window.location.replace('dashboard.html'); }, 600);
    } else {
      setBtnLoading(btn, false);
      showError('Invalid credentials. Try: doctor / kidney123');
    }
  }, 900);
}

/* ── LOGOUT ── */
function doLogout() {
  if (confirm('Sign out of KidneyXAI?')) {
    localStorage.removeItem('xai_logged_in');
    localStorage.removeItem('xai_user');
    window.location.replace('login.html');
  }
}

/* ── AUTH GUARD (call on protected pages) ── */
function requireAuth() {
  if (localStorage.getItem('xai_logged_in') !== 'true') {
    window.location.replace('login.html');
    return false;
  }
  return true;
}

/* ── GET CURRENT USER ── */
function getCurrentUser() {
  const str = localStorage.getItem('xai_user');
  if (!str) return { name: 'Dr. Gayathri Dili', role: 'Nephrologist' };
  try { return JSON.parse(str); }
  catch { return { name: 'Dr. Gayathri Dili', role: 'Nephrologist' }; }
}

/* ── HELPERS ── */
function showError(msg) {
  const el = document.getElementById('errorMsg');
  if (!el) return;
  el.textContent = msg;
  el.style.display = 'block';
}

function setBtnLoading(btn, loading) {
  if (!btn) return;
  const text    = document.getElementById('btnText');
  const spinner = document.getElementById('btnSpinner');
  if (loading) {
    if (text)    text.textContent = 'Signing in…';
    if (spinner) spinner.style.display = 'inline-block';
    btn.disabled = true;
  } else {
    if (text)    text.textContent = 'Sign In';
    if (spinner) spinner.style.display = 'none';
    btn.disabled = false;
  }
}
