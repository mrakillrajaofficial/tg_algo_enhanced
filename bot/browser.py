"""
bot/browser.py
Playwright-based browser controller for Olymptrade.

Handles:
  • Login with session persistence (avoids re-login every run)
  • Asset selection
  • Fixed Time Trade (FTT) — click UP/DOWN + set duration
  • Forex/CFD trade        — click BUY/SELL + set stop-loss
  • Screenshot on every action for audit trail
"""
import asyncio
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from playwright.async_api import async_playwright, Page, Browser, BrowserContext, TimeoutError as PWTimeout

from config import settings
from models.predictor import Signal

log = logging.getLogger("browser")

# Resolve project paths (settings may not provide BASE_DIR/DATA_DIR)
ROOT = Path(__file__).resolve().parents[1]
SESSION_FILE = os.path.join(ROOT, "data", "session.json")
SCREENSHOT_DIR = os.path.join(settings.LOG_DIR, "screenshots")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)


class OlymtradeBot:
    """
    Async Playwright controller.

    Use as an async context manager:

        async with OlymtradeBot() as bot:
            await bot.place_ftt_trade(Signal.BUY, 60)
    """

    def __init__(self):
        self._pw = None
        self._browser: Optional[Browser] = None
        self._ctx: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._logged_in = False
        self._active_asset_cache: Optional[str] = None
        self._active_asset_cache_ts = 0.0

    # ── Lifecycle ───────────────────────────────────────────────

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *_):
        await self.stop()

    async def start(self):
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(
            headless=settings.HEADLESS,
            args=["--no-sandbox", "--disable-blink-features=AutomationControlled"],
        )

        if os.path.exists(SESSION_FILE):
            self._ctx = await self._browser.new_context(
                storage_state=SESSION_FILE,
                viewport={"width": 1366, "height": 768},
            )
            log.info("Loaded saved browser session")
        else:
            self._ctx = await self._browser.new_context(viewport={"width": 1366, "height": 768})

        self._page = await self._ctx.new_page()
        # Stealth
        await self._page.add_init_script("Object.defineProperty(navigator,'webdriver',{get:()=>undefined})")

    async def stop(self):
        if self._ctx:
            try:
                await self._ctx.storage_state(path=SESSION_FILE)
                log.info("Browser session saved")
            except Exception as e:
                log.warning(f"Could not save browser session: {e}")
        if self._browser:
            try:
                await self._browser.close()
            except Exception as e:
                log.warning(f"Browser close failed during shutdown: {e}")
        if self._pw:
            try:
                await self._pw.stop()
            except Exception as e:
                log.warning(f"Playwright stop failed during shutdown: {e}")

    async def is_alive(self) -> bool:
        """Health check used by the supervisor: True if the page is responsive."""
        try:
            if not self._page or self._page.is_closed():
                return False
            state = await self._page.evaluate("() => document.readyState")
            return state in ("interactive", "complete")
        except Exception:
            return False

    # ── Authentication ──────────────────────────────────────────

    async def login(self) -> bool:
        """Log in with email/password, or fallback to manual Google Sign-In."""
        page = self._page

        # Resilient navigation
        try:
            try:
                await page.goto("https://olymptrade.com", wait_until="load", timeout=30_000)
            except PWTimeout:
                log.warning("Page load timed out; falling back to commit.")
                await page.goto("https://olymptrade.com", wait_until="commit", timeout=30_000)
            await asyncio.sleep(2)
        except Exception as e:
            log.error(f"Navigation failed: {e}")
            return False

        # Quick logged-in check
        try:
            if await page.locator(".platform-chart, .trade-panel, .chart-wrapper").count() > 0:
                log.info("Already logged in (session reused)")
                self._logged_in = True
                return True
        except Exception:
            pass

        log.info("Logging in to Olymptrade...")

        has_credentials = bool(settings.EMAIL and settings.PASSWORD and "@" in settings.EMAIL)

        if has_credentials:
            # 1) Try to open the sign-in modal using playright click fallbacks
            opened = False
            for selector in [
                'button[data-test="action-sign-in"]',
                'button:has-text("Sign in")',
                'text=Sign in',
                'button:has-text("Log in")',
            ]:
                try:
                    await page.click(selector, timeout=2000, force=True)
                    opened = True
                    await asyncio.sleep(0.6)
                    break
                except Exception:
                    continue

            # 2) Wait for email field to appear (try several selectors)
            email_selectors = ['input[type="email"]', 'input[name="email"]', 'input[placeholder*="email"]', 'input[type="text"]']
            found_email = None
            for sel in email_selectors:
                try:
                    await page.wait_for_selector(sel, state="visible", timeout=4000)
                    found_email = sel
                    break
                except Exception:
                    continue

            if not found_email:
                log.warning("Auto-login: email field not found after opening modal")
            else:
                try:
                    await page.fill(found_email, settings.EMAIL, timeout=4000)
                    # password
                    pass_selectors = ['input[type="password"]', 'input[name="password"]']
                    found_pass = None
                    for ps in pass_selectors:
                        try:
                            await page.wait_for_selector(ps, state="visible", timeout=2000)
                            found_pass = ps
                            break
                        except Exception:
                            continue
                    if found_pass:
                        await page.fill(found_pass, settings.PASSWORD, timeout=3000)
                    await self._screenshot("before_login")
                    # try submit
                    for btn in ['button[type="submit"]', '.login-btn', '.sign-in-btn', 'button:has-text("Sign in")', 'button:has-text("Log in")']:
                        try:
                            await page.click(btn, timeout=3000)
                            break
                        except Exception:
                            continue
                    await asyncio.sleep(3)
                    if await page.locator(".platform-chart, .trade-panel, .chart-wrapper").count() > 0:
                        log.info("Automatic login successful!")
                        self._logged_in = True
                        try:
                            await self._ctx.storage_state(path=SESSION_FILE)
                        except Exception:
                            pass
                        return True
                except Exception as e:
                    log.warning(f"Auto-login failed: {e}")

        # Manual sign-in fallback (useful for Google OAuth)
        log.info("MANUAL SIGN-IN if required — waiting up to 180s")
        for i in range(180):
            try:
                url = page.url.lower()
                logged = (
                    await page.locator(".platform-chart, .trade-panel, .chart-wrapper, .sidebar, .user-avatar, [data-test='deposit-button']").count() > 0
                ) or any(k in url for k in ("platform", "cabinet", "dashboard"))
                if logged:
                    log.info(f"Login detected! URL={page.url}")
                    self._logged_in = True
                    try:
                        await self._ctx.storage_state(path=SESSION_FILE)
                    except Exception:
                        pass
                    return True
            except Exception:
                pass
            await asyncio.sleep(1)
            if i % 15 == 0 and i > 0:
                log.info(f"Waiting for manual sign-in... ({180-i}s left) | {page.url}")

        log.error("Login timed out (180s)")
        await self._screenshot("login_timeout")
        return False

    async def select_asset(self, asset: str) -> bool:
        try:
            await self._clear_blocking_overlays()
            if await self._active_asset_matches(asset):
                log.info(f"Asset already active: {asset}")
                await self._close_asset_search_picker()
                await self._focus_trade_chart()
                return True

            for attempt in range(1, 4):
                log.info(f"Selecting asset {asset} (attempt {attempt}/3)")

                if not await self._open_asset_picker():
                    log.warning("Asset picker did not open")
                    await self._screenshot("asset_picker_not_open")

                search = await self._find_asset_search_input()
                if not search:
                    log.warning("Asset search input not found")
                    await self._screenshot("asset_search_input_not_found")
                    await asyncio.sleep(1.0)
                    continue

                await search.click(timeout=1000)
                await search.fill(asset, timeout=1000)
                await asyncio.sleep(0.25)

                option = await self._find_asset_option(asset)
                if not option:
                    log.warning(f"Asset option not found: {asset}")
                    await asyncio.sleep(1.0)
                    continue

                await self._safe_click(option, timeout=1500)
                if await self.wait_for_active_asset(asset, timeout_s=8.0) or await self._asset_selection_confirmed(asset):
                    log.info(f"Asset chart verified active: {asset}")
                    self._mark_active_asset(asset)
                    await self._close_asset_search_picker()
                    await self._focus_trade_chart()
                    return True

                log.warning(f"Asset did not become active after click: {asset}")
                await asyncio.sleep(0.5)

            await self._screenshot("asset_selection_timeout")
            return False
        except Exception as e:
            log.warning(f"Asset selection failed: {e}")
            return False

    async def wait_for_active_asset(self, asset: str, timeout_s: float = 30.0) -> bool:
        if self._active_asset_cache_matches(asset, max_age_s=15.0):
            return True

        deadline = asyncio.get_running_loop().time() + timeout_s
        while asyncio.get_running_loop().time() < deadline:
            if await self._active_asset_matches(asset):
                self._mark_active_asset(asset)
                return True
            await asyncio.sleep(0.2)
        return False

    async def ensure_active_asset(self, asset: str, timeout_s: float = 45.0) -> bool:
        if self._active_asset_cache_matches(asset, max_age_s=10.0):
            return await self._prepare_trade_chart()
        if await self.wait_for_active_asset(asset, timeout_s=1.0):
            return await self._prepare_trade_chart()
        if not await self.select_asset(asset):
            return False
        return await self._prepare_trade_chart()

    async def _prepare_trade_chart(self) -> bool:
        if not await self._wait_for_trade_chart_ready(timeout_s=20.0):
            log.warning("Trade chart/panel not confirmed ready")
            return False
        await self._focus_trade_chart()
        return True

    async def _wait_for_trade_chart_ready(self, timeout_s: float = 20.0) -> bool:
        selectors = [
            ".platform-chart",
            ".trade-panel",
            ".chart-wrapper",
            "canvas",
            '[class*="chart" i]',
            '[class*="trade" i][class*="panel" i]',
        ]
        deadline = asyncio.get_running_loop().time() + timeout_s
        while asyncio.get_running_loop().time() < deadline:
            if await self._try_visible_selectors(selectors):
                return True
            await asyncio.sleep(0.5)
        return False

    async def _focus_trade_chart(self):
        selectors = [
            ".platform-chart",
            ".chart-wrapper",
            "canvas",
            '[class*="chart" i]',
        ]
        target = await self._try_visible_selectors(selectors)
        if target:
            try:
                await target.click(timeout=1500, position={"x": 20, "y": 20})
            except Exception:
                pass

    async def _close_asset_search_picker(self):
        selectors = [
            '[role="dialog"] button[aria-label*="close" i]',
            '[role="dialog"] [role="button"][aria-label*="close" i]',
            '[data-test*="asset" i] button[aria-label*="close" i]',
            '[data-test*="instrument" i] button[aria-label*="close" i]',
            '[class*="asset" i] button[aria-label*="close" i]',
            '[class*="instrument" i] button[aria-label*="close" i]',
            '[class*="modal" i] button[aria-label*="close" i]',
            '[class*="close" i]',
        ]

        closer = await self._try_selectors(selectors)
        if closer:
            try:
                await self._safe_click(closer, timeout=1200)
                await asyncio.sleep(0.2)
                return
            except Exception:
                pass

        try:
            clicked = await self._page.evaluate(
                """
                () => {
                    const isVisible = (el) => {
                        const rect = el.getBoundingClientRect();
                        const style = window.getComputedStyle(el);
                        return rect.width > 8 &&
                            rect.height > 8 &&
                            style.visibility !== 'hidden' &&
                            style.display !== 'none';
                    };

                    const searchInputs = [...document.querySelectorAll('input')].filter((el) => {
                        if (!isVisible(el)) return false;
                        const label = [
                            el.getAttribute('placeholder') || '',
                            el.getAttribute('aria-label') || '',
                            el.getAttribute('name') || '',
                            el.className || '',
                        ].join(' ').toLowerCase();
                        return label.includes('search') ||
                            label.includes('asset') ||
                            label.includes('instrument') ||
                            label.includes('pair') ||
                            label.includes('symbol');
                    });

                    const pickerOpen = searchInputs.length > 0 || [...document.querySelectorAll(
                        '[role="dialog"],[class*="modal" i],[class*="asset" i],[class*="instrument" i]'
                    )].some((el) => isVisible(el) && el.querySelector('input'));

                    if (!pickerOpen) {
                        return false;
                    }

                    const inputRect = searchInputs[0]?.getBoundingClientRect();
                    const isSearchClearButton = (rect) => inputRect &&
                        rect.left >= inputRect.left &&
                        rect.right <= inputRect.right + 10 &&
                        rect.top >= inputRect.top - 10 &&
                        rect.bottom <= inputRect.bottom + 10;

                    const candidates = [...document.querySelectorAll(
                        'button,[role="button"],[aria-label],[class*="close" i],[class*="cross" i]'
                    )].filter(isVisible).map((el) => {
                        const rect = el.getBoundingClientRect();
                        const label = [
                            el.getAttribute('aria-label') || '',
                            el.getAttribute('title') || '',
                            el.className || '',
                            el.innerText || '',
                            el.textContent || '',
                        ].join(' ').trim().toLowerCase();

                        const namedClose = label.includes('close') ||
                            label.includes('cross') ||
                            label === 'x' ||
                            label === '×';
                        const topLeftClose = rect.left < 120 &&
                            rect.top < 120 &&
                            rect.width >= 24 &&
                            rect.width <= 72 &&
                            rect.height >= 24 &&
                            rect.height <= 72;

                        return { el, rect, namedClose, topLeftClose, searchClear: isSearchClearButton(rect) };
                    }).filter((item) => (item.namedClose || item.topLeftClose) && !item.searchClear);

                    candidates.sort((a, b) => {
                        if (a.topLeftClose !== b.topLeftClose) return a.topLeftClose ? -1 : 1;
                        if (a.namedClose !== b.namedClose) return a.namedClose ? -1 : 1;
                        return (a.rect.top + a.rect.left) - (b.rect.top + b.rect.left);
                    });

                    let target = candidates[0]?.el;

                    if (!target) {
                        for (const point of [[40, 40], [32, 40], [48, 40], [40, 32], [56, 56]]) {
                            const el = document.elementFromPoint(point[0], point[1]);
                            const button = el?.closest?.('button,[role="button"]');
                            if (button && isVisible(button) && !isSearchClearButton(button.getBoundingClientRect())) {
                                target = button;
                                break;
                            }
                        }
                    }

                    if (!target) {
                        return false;
                    }

                    target.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
                    target.dispatchEvent(new PointerEvent('pointerup', { bubbles: true }));
                    target.dispatchEvent(new MouseEvent('click', { bubbles: true }));
                    return true;
                }
                """
            )
            if clicked:
                await asyncio.sleep(0.2)
                return
        except Exception:
            pass

        try:
            await self._page.keyboard.press("Escape")
            await asyncio.sleep(0.2)
        except Exception:
            pass

    async def _open_asset_picker(self) -> bool:
        await self._clear_blocking_overlays()
        plus = await self._find_plus_asset_button()
        if plus:
            await self._safe_click(plus, timeout=1200)
            await asyncio.sleep(0.25)
            return bool(await self._find_asset_search_input() or await self._asset_picker_visible())

        fallback_selectors = [
            '[data-test*="add" i][data-test*="asset" i]',
            '[data-test*="add" i][data-test*="instrument" i]',
            '[data-test*="instrument" i]',
            '[data-test*="symbol" i]',
            '[data-test*="asset" i]',
            '[class*="add" i][class*="asset" i]',
            '[class*="add" i][class*="instrument" i]',
            '[class*="instrument" i]',
            '[class*="symbol" i]',
            '[class*="asset" i]',
            '[class*="pair" i]',
            'button:has-text("OTC")',
            'button:has-text("/")',
        ]

        opener = await self._try_selectors(fallback_selectors)
        if opener:
            await self._safe_click(opener, timeout=1200)
            await asyncio.sleep(0.25)
            return bool(await self._find_asset_search_input() or await self._asset_picker_visible())

        return await self._open_asset_picker_by_position()

    async def _open_asset_picker_by_position(self) -> bool:
        """Last-resort picker opener for headless deployments with unstable selectors."""
        try:
            opened = await self._page.evaluate(
                """
                () => {
                    const isVisible = (el) => {
                        const rect = el.getBoundingClientRect();
                        const style = window.getComputedStyle(el);
                        return rect.width > 8 &&
                            rect.height > 8 &&
                            style.visibility !== 'hidden' &&
                            style.display !== 'none' &&
                            style.pointerEvents !== 'none';
                    };

                    const scoreElement = (el) => {
                        const rect = el.getBoundingClientRect();
                        const text = [
                            el.innerText || '',
                            el.textContent || '',
                            el.getAttribute('aria-label') || '',
                            el.getAttribute('title') || '',
                            el.getAttribute('data-test') || '',
                            el.className || '',
                        ].join(' ').toLowerCase();

                        let score = 0;
                        if (text.includes('/') || text.includes('otc')) score += 80;
                        if (text.includes('asset') || text.includes('instrument') || text.includes('pair')) score += 60;
                        if (text.includes('eur') || text.includes('usd') || text.includes('aud')) score += 25;
                        if (rect.top < 180) score += 40;
                        if (rect.left < 420) score += 25;
                        if (rect.width > 40 && rect.width < 420) score += 10;
                        return score;
                    };

                    const candidates = [...document.querySelectorAll(
                        'button,[role="button"],[data-test],[class*="asset" i],[class*="instrument" i],[class*="symbol" i],[class*="pair" i],div,span'
                    )].filter(isVisible).map((el) => ({ el, score: scoreElement(el) }))
                        .filter((item) => item.score >= 80)
                        .sort((a, b) => b.score - a.score);

                    const target = candidates[0]?.el;
                    if (!target) return false;

                    target.scrollIntoView({ block: 'center', inline: 'center' });
                    target.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
                    target.dispatchEvent(new PointerEvent('pointerup', { bubbles: true }));
                    target.dispatchEvent(new MouseEvent('click', { bubbles: true }));
                    return true;
                }
                """
            )
            if opened:
                await asyncio.sleep(0.35)
                if await self._find_asset_search_input() or await self._asset_picker_visible():
                    return True
        except Exception:
            pass

        for x, y in ((80, 80), (150, 80), (240, 80), (330, 80), (120, 120), (240, 120)):
            try:
                await self._page.mouse.click(x, y)
                await asyncio.sleep(0.25)
                if await self._find_asset_search_input() or await self._asset_picker_visible():
                    return True
            except Exception:
                continue

        return False

    async def _find_plus_asset_button(self):
        plus_selectors = [
            'button[aria-label*="asset" i][aria-label*="add" i]',
            'button[aria-label*="instrument" i][aria-label*="add" i]',
            '[role="button"][aria-label*="asset" i][aria-label*="add" i]',
            '[role="button"][aria-label*="instrument" i][aria-label*="add" i]',
            '[data-test*="add" i]',
            '[data-test*="plus" i]',
            '[data-id*="add" i]',
            '[data-id*="plus" i]',
            '[class*="asset" i] button:has-text("+")',
            '[class*="instrument" i] button:has-text("+")',
            'button:has-text("+")',
            '[role="button"]:has-text("+")',
            '[class*="plus" i]',
            '[class*="add" i]',
        ]

        button = await self._try_selectors(plus_selectors)
        if button:
            return button

        js = """
        () => {
            const candidates = [...document.querySelectorAll(
                'button,[role="button"],[class*="add" i],[class*="plus" i]'
            )];

            const visible = candidates.filter((el) => {
                const rect = el.getBoundingClientRect();
                const style = window.getComputedStyle(el);

                if (
                    rect.width < 8 ||
                    rect.height < 8 ||
                    style.visibility === 'hidden' ||
                    style.display === 'none'
                ) {
                    return false;
                }

                const label = [
                    el.getAttribute('aria-label') || '',
                    el.getAttribute('title') || '',
                    el.getAttribute('data-test') || '',
                    el.getAttribute('data-id') || '',
                    el.className || '',
                    el.textContent || '',
                ].join(' ').toLowerCase();

                return (
                    label.includes('+') ||
                    label.includes('plus') ||
                    label.includes('add') ||
                    label.includes('asset') ||
                    label.includes('instrument')
                );
            });

            visible.sort((a, b) => {
                const ar = a.getBoundingClientRect();
                const br = b.getBoundingClientRect();

                const as = (ar.top < 180 ? 0 : 1000) + ar.left + ar.width + ar.height;
                const bs = (br.top < 180 ? 0 : 1000) + br.left + br.width + br.height;

                return as - bs;
            });

            if (visible[0]) {
                visible[0].setAttribute('data-auto-asset-plus-button', 'true');
                return true;
            }

            return false;
        }
        """

        try:
            if await self._page.evaluate(js):
                return await self._try_selectors(['[data-auto-asset-plus-button="true"]'])
        except Exception:
            pass

        return None

    async def _find_asset_search_input(self):
        selectors = [
            'input[placeholder*="search" i]',
            'input[placeholder*="asset" i]',
            'input[placeholder*="instrument" i]',
            'input[placeholder*="pair" i]',
            'input[class*="search" i]',
            'input[data-test*="search" i]',
            'input[type="search"]',
        ]
        return await self._try_selectors(selectors)

    async def _find_asset_option(self, asset: str):
        aliases = self._asset_aliases(asset)
        selectors = [
            f'button:has-text("{asset}")',
            f'[role="option"]:has-text("{asset}")',
            f'[role="menuitem"]:has-text("{asset}")',
            f'li:has-text("{asset}")',
            f'[data-test*="asset" i]:has-text("{asset}")',
            f'[data-test*="instrument" i]:has-text("{asset}")',
            f'div:has-text("{asset}")',
        ]

        option = await self._try_selectors(selectors)
        if option:
            return option

        try:
            locator = self._page.get_by_text(asset, exact=True).first
            if await locator.count() > 0 and await locator.is_visible(timeout=500):
                return locator
        except Exception:
            pass

        try:
            found = await self._page.evaluate(
                """
                (aliases) => {
                    const normalize = (text) => (text || '').toUpperCase().replace(/[^A-Z0-9]+/g, '');
                    const targets = aliases.map(normalize).filter(Boolean);
                    const candidates = [...document.querySelectorAll(
                        'button,[role="option"],[role="menuitem"],li,[data-test*="asset" i],[data-test*="instrument" i],div'
                    )].filter((el) => {
                        const rect = el.getBoundingClientRect();
                        const style = window.getComputedStyle(el);
                        return rect.width > 12 &&
                            rect.height > 12 &&
                            style.visibility !== 'hidden' &&
                            style.display !== 'none';
                    }).map((el) => {
                        const text = [
                            el.innerText || '',
                            el.textContent || '',
                            el.getAttribute('aria-label') || '',
                            el.getAttribute('title') || '',
                            el.getAttribute('data-test') || '',
                            el.getAttribute('data-id') || ''
                        ].join(' ');
                        const norm = normalize(text);
                        const exact = targets.some((target) => norm === target);
                        const contains = targets.some((target) =>
                            norm.includes(target) || (norm.length >= 6 && target.includes(norm))
                        );
                        const rect = el.getBoundingClientRect();
                        const roleScore = ['BUTTON', 'LI'].includes(el.tagName) || el.getAttribute('role') ? 0 : 100000;
                        return { el, exact, contains, area: rect.width * rect.height, roleScore };
                    }).filter((item) => item.exact || item.contains);

                    candidates.sort((a, b) => {
                        if (a.exact !== b.exact) return a.exact ? -1 : 1;
                        if (a.roleScore !== b.roleScore) return a.roleScore - b.roleScore;
                        return a.area - b.area;
                    });

                    if (candidates[0]) {
                        candidates[0].el.setAttribute('data-auto-asset-option', 'true');
                        return true;
                    }
                    return false;
                }
                """,
                aliases,
            )
            if found:
                return await self._try_selectors(['[data-auto-asset-option="true"]'])
        except Exception:
            pass

        return None

    async def _active_asset_matches(self, asset: str) -> bool:
        if self._active_asset_cache_matches(asset, max_age_s=2.0):
            return True

        normalized = self._normalize_asset(asset)

        selectors = [
            '[data-test*="active" i][data-test*="asset" i]',
            '[data-test*="selected" i][data-test*="asset" i]',
            '[data-test*="instrument" i]',
            '[data-test*="symbol" i]',
            '[class*="active" i][class*="asset" i]',
            '[class*="selected" i][class*="asset" i]',
            '[class*="current" i][class*="asset" i]',
            '[class*="instrument" i]',
            '[class*="symbol" i]',
            '[class*="pair" i]',
        ]

        for sel in selectors:
            try:
                elements = await self._page.query_selector_all(sel)
                for el in elements[:10]:
                    if not await el.is_visible():
                        continue

                    text = (await el.inner_text()).strip()
                    candidate = self._normalize_asset(text)
                    if normalized and (normalized in candidate or (len(candidate) >= 6 and candidate in normalized)):
                        self._mark_active_asset(asset)
                        return True
            except Exception:
                continue

        try:
            active_text = await self._page.evaluate(
                """
                () => {
                    const selectors = [
                        '[data-test*="active" i][data-test*="asset" i]',
                        '[data-test*="selected" i][data-test*="asset" i]',
                        '[data-test*="instrument" i]',
                        '[data-test*="symbol" i]',
                        '[class*="active" i][class*="asset" i]',
                        '[class*="selected" i][class*="asset" i]',
                        '[class*="current" i][class*="asset" i]',
                        '[class*="instrument" i]',
                        '[class*="symbol" i]',
                        '[class*="pair" i]',
                        '.assets-tabs__item_active',
                        '.asset-tab.active',
                        '.asset-tab--active'
                    ];

                    const parts = [];
                    for (const selector of selectors) {
                        for (const el of document.querySelectorAll(selector)) {
                            const rect = el.getBoundingClientRect();
                            const style = window.getComputedStyle(el);
                            if (
                                rect.width > 0 &&
                                rect.height > 0 &&
                                style.visibility !== 'hidden' &&
                                style.display !== 'none'
                            ) {
                                parts.push(el.innerText || el.textContent || '');
                            }
                        }
                    }
                    return parts.join(' ');
                }
                """
            )
            active_normalized = self._normalize_asset(active_text)
            if normalized and (
                normalized in active_normalized or
                (len(active_normalized) >= 6 and active_normalized in normalized)
            ):
                self._mark_active_asset(asset)
                return True
        except Exception:
            pass

        return False

    async def _asset_visible(self, asset: str) -> bool:
        try:
            normalized = self._normalize_asset(asset)
            aliases = self._asset_aliases(asset)
            for alias in aliases:
                visible = self._page.get_by_text(alias, exact=True).first
                if await visible.count() > 0 and await visible.is_visible(timeout=500):
                    return True

            text = await self._page.locator("body").inner_text(timeout=1000)
            body = self._normalize_asset(text)
            return bool(normalized and normalized in body)
        except Exception:
            return False

    async def _asset_selection_confirmed(self, asset: str) -> bool:
        if await self._active_asset_matches(asset):
            return True
        if await self._asset_picker_visible():
            return False
        return await self._asset_visible(asset)

    async def _asset_picker_visible(self) -> bool:
        selectors = [
            '[role="dialog"]:has-text("Asset")',
            '[role="dialog"]:has-text("Instrument")',
            '[class*="modal" i]:has-text("Asset")',
            '[class*="asset" i]:has(input)',
            '[class*="instrument" i]:has(input)',
        ]
        return await self._try_selectors(selectors) is not None

    async def _try_visible_selectors(self, selectors: list):
        for sel in selectors:
            try:
                el = self._page.locator(sel).first
                if await el.count() > 0 and await el.is_visible(timeout=250):
                    return el
            except Exception:
                pass

        return None

    async def _try_selectors(self, selectors: list):
        for sel in selectors:
            try:
                el = self._page.locator(sel).first
                if await el.count() > 0 and await el.is_visible(timeout=250) and await el.is_enabled(timeout=250):
                    return el
            except Exception:
                pass

        return None

    def _normalize_asset(self, text: str) -> str:
        return re.sub(r"[^A-Z0-9]+", "", (text or "").upper())

    def _asset_aliases(self, asset: str) -> list[str]:
        asset = asset or ""
        compact = re.sub(r"[^A-Z0-9]+", "", asset.upper())
        aliases = [asset]

        if compact.endswith("OTC"):
            base = compact[:-3]
            aliases.extend([f"{base}-OTC", f"{base} OTC"])
            if len(base) == 6:
                aliases.extend([f"{base[:3]}/{base[3:]} OTC", f"{base[:3]}/{base[3:]}-OTC"])
        elif len(compact) == 6:
            aliases.extend([f"{compact[:3]}/{compact[3:]}", compact])

        return list(dict.fromkeys(alias for alias in aliases if alias))

    def _mark_active_asset(self, asset: str):
        self._active_asset_cache = self._normalize_asset(asset)
        self._active_asset_cache_ts = asyncio.get_running_loop().time()

    def _active_asset_cache_matches(self, asset: str, max_age_s: float) -> bool:
        if not self._active_asset_cache:
            return False

        age = asyncio.get_running_loop().time() - self._active_asset_cache_ts
        return age <= max_age_s and self._normalize_asset(asset) == self._active_asset_cache

    # ── Trade helpers ───────────────────────────────────────────

    async def set_amount(self, amount: float):
        page = self._page
        for sel in ['input[data-test="deal-amount-input"]', 'input[data-test="amount"]', '.amount-input input', 'input.trade-amount']:
            try:
                await page.fill(sel, str(int(amount)), timeout=2000)
                await asyncio.sleep(0.2)
                return
            except Exception:
                continue
        log.warning("Could not set trade amount")

    async def place_ftt_trade(self, signal: Signal, duration_seconds: int) -> bool:
        try:
            await self._clear_blocking_overlays()
            if not await self._prepare_trade_chart():
                return False
            await self._switch_trade_mode('ftt')
            await self._set_ftt_duration(duration_seconds)
            await self.set_amount(settings.TRADE_AMOUNT)
            await self._screenshot(f"ftt_before_{signal.value.lower()}")
            if signal == Signal.BUY:
                await self._click_trade_button([
                    'button[data-test="deal-button-up"]',
                    'button:has-text("Up")',
                    'button:has-text("Higher")',
                    'button:has-text("Buy")',
                    '[class*="deal" i][class*="up" i]',
                    '[class*="button" i][class*="up" i]',
                ], "up")
                log.info(f"FTT UP placed | {duration_seconds}s")
            else:
                await self._click_trade_button([
                    'button[data-test="deal-button-down"]',
                    'button:has-text("Down")',
                    'button:has-text("Lower")',
                    'button:has-text("Sell")',
                    '[class*="deal" i][class*="down" i]',
                    '[class*="button" i][class*="down" i]',
                ], "down")
                log.info(f"FTT DOWN placed | {duration_seconds}s")
            asyncio.create_task(self._delayed_screenshot(f"ftt_after_{signal.value.lower()}", delay_s=0.4))
            return True
        except Exception as e:
            log.error(f"FTT trade failed: {e}")
            await self._screenshot('ftt_error')
            return False

    async def _click_trade_button(self, selectors: list[str], direction: str):
        await self._clear_blocking_overlays()
        button = await self._try_selectors(selectors)
        if button:
            await self._safe_click(button, timeout=2500)
            return

        clicked = await self._page.evaluate(
            """
            (direction) => {
                const targetWords = direction === 'up'
                    ? ['up', 'higher', 'buy']
                    : ['down', 'lower', 'sell'];
                const nodes = [...document.querySelectorAll('button,[role="button"],div,a')]
                    .filter((el) => {
                        const rect = el.getBoundingClientRect();
                        const style = window.getComputedStyle(el);
                        if (
                            rect.width < 20 ||
                            rect.height < 20 ||
                            style.visibility === 'hidden' ||
                            style.display === 'none'
                        ) {
                            return false;
                        }
                        const label = [
                            el.innerText || '',
                            el.textContent || '',
                            el.getAttribute('aria-label') || '',
                            el.getAttribute('title') || '',
                            el.className || ''
                        ].join(' ').toLowerCase();
                        return targetWords.some((word) => label.includes(word));
                    });
                nodes.sort((a, b) => b.getBoundingClientRect().right - a.getBoundingClientRect().right);
                if (nodes[0]) {
                    nodes[0].click();
                    return true;
                }
                return false;
            }
            """,
            direction,
        )
        if not clicked:
            raise RuntimeError(f"{direction.upper()} trade button not found")

    async def _set_ftt_duration(self, seconds: int):
        page = self._page
        labels = self._ftt_duration_labels(seconds)
        # try picker buttons
        for label in labels:
            try:
                await page.click(f'button:has-text("{label}")', timeout=1200)
                await asyncio.sleep(0.2)
                return
            except Exception:
                continue

    def _ftt_duration_labels(self, seconds: int) -> list[str]:
        labels: list[str] = []
        if seconds >= 60:
            mins = seconds // 60
            labels.extend([f"{mins} min", f"{mins}m"])
            labels.extend([f"{seconds} sec", f"{seconds}s"])
        else:
            labels.extend([f"{seconds} sec", f"{seconds}s"])
        if seconds == 60:
            labels = ["1 min", "1m", "60 sec", "60s"] + labels
        return list(dict.fromkeys(labels))

    async def place_forex_trade(self, signal: Signal) -> bool:
        page = self._page
        try:
            if not await self._prepare_trade_chart():
                return False
            await self._switch_trade_mode('forex')
            await self.set_amount(settings.TRADE_AMOUNT)
            await self._screenshot(f'forex_before_{signal.value.lower()}')
            if signal == Signal.BUY:
                await page.locator('button[data-test="buy-btn"], button:has-text("Buy")').first.click(timeout=5000)
            else:
                await page.locator('button[data-test="sell-btn"], button:has-text("Sell")').first.click(timeout=5000)
            await asyncio.sleep(0.8)
            await self._screenshot(f'forex_after_{signal.value.lower()}')
            # confirm dialog
            try:
                if await page.locator('button:has-text("Confirm"), .confirm-btn').count() > 0:
                    await page.locator('button:has-text("Confirm"), .confirm-btn').first.click()
            except Exception:
                pass
            return True
        except Exception as e:
            log.error(f"Forex trade failed: {e}")
            await self._screenshot('forex_error')
            return False

    async def _set_forex_stop_loss(self):
        page = self._page
        try:
            sl = page.locator('input[data-test="stop-loss"], .stop-loss-input')
            if await sl.count() > 0:
                # best-effort: leave empty or set small value
                await sl.first.fill(str(settings.STOP_LOSS_PCT))
        except Exception:
            pass

    async def _switch_trade_mode(self, mode: str):
        page = self._page
        try:
            await self._clear_blocking_overlays()
            if mode == 'ftt':
                sel = 'button:has-text("Fixed Time"), [data-test="ftt-tab"]'
            else:
                sel = 'button:has-text("Forex"), [data-test="forex-tab"]'
            try:
                await page.click(sel, timeout=1500, force=True)
                await asyncio.sleep(0.6)
            except Exception:
                pass
        except Exception:
            pass

    # ── Utilities ──────────────────────────────────────────────

    async def _screenshot(self, label: str):
        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(SCREENSHOT_DIR, f"{ts}_{label}.png")
            if self._page:
                await self._page.screenshot(path=path, timeout=5000)
        except Exception:
            pass

    async def _delayed_screenshot(self, label: str, delay_s: float = 0.4):
        await asyncio.sleep(delay_s)
        await self._screenshot(label)

    async def _safe_click(self, locator, timeout: int = 1500):
        try:
            await locator.click(timeout=timeout)
            return
        except Exception:
            await self._clear_blocking_overlays()
            await locator.click(timeout=timeout, force=True)

    async def _clear_blocking_overlays(self):
        if not self._page:
            return
        try:
            await self._page.evaluate(
                """
                () => {
                    const selectors = [
                        '#ui-push-notification-notification-request',
                        '#notifications',
                        '[class*="notification" i]',
                        '[class*="push" i]',
                        '[data-test*="notification" i]',
                        '[aria-label*="notification" i]'
                    ];

                    for (const selector of selectors) {
                        for (const el of document.querySelectorAll(selector)) {
                            const rect = el.getBoundingClientRect();
                            const style = window.getComputedStyle(el);
                            const visible = rect.width > 0 && rect.height > 0 &&
                                style.visibility !== 'hidden' &&
                                style.display !== 'none';
                            if (visible) {
                                el.style.pointerEvents = 'none';
                            }
                        }
                    }

                    for (const text of ['Not now', 'Block', 'Later', 'Maybe later', 'No thanks']) {
                        const buttons = [...document.querySelectorAll('button,[role="button"]')];
                        const btn = buttons.find((el) => (el.innerText || el.textContent || '').trim() === text);
                        if (btn) {
                            btn.click();
                        }
                    }
                }
                """
            )
        except Exception:
            pass

    # ── Close / Cancel helpers (best-effort, UI-driven) ─────────────
    async def close_active_position(self, signal: Signal, entry_price: float) -> bool:
        """Attempt to close the most-recent active position matching the direction.
        This is a best-effort UI action: it tries several selectors commonly
        present in trading platforms. Returns True if a close action was performed.
        """
        page = self._page
        try:
            # try positions panel close buttons
            # look for rows containing direction and price, then click close
            rows = ['.position-row', '.open-position', '.deal-row']
            for r in rows:
                try:
                    nodes = await page.locator(r).all()
                    for n in nodes:
                        try:
                            txt = await n.inner_text()
                            if (signal.value in txt or signal.name in txt) and str(entry_price)[:6] in txt:
                                # find close button inside this row
                                try:
                                    btn = n.locator('button:has-text("Close"), button.close-btn')
                                    if await btn.count() > 0:
                                        await btn.first.click()
                                        await asyncio.sleep(0.5)
                                        await self._screenshot('early_close')
                                        return True
                                except Exception:
                                    continue
                        except Exception:
                            continue
                except Exception:
                    continue

            # generic close button fallback
            for sel in ['button:has-text("Close"), .close-position, .close-deal, button.close']:
                try:
                    await page.click(sel, timeout=1200)
                    await asyncio.sleep(0.4)
                    await self._screenshot('early_close_fallback')
                    return True
                except Exception:
                    continue
        except Exception:
            pass
        return False

    async def get_current_price(self) -> Optional[float]:
        try:
            title = await self._page.title()
            import re
            m = re.search(r"([0-9.,]+)", title)
            if m:
                return float(m.group(1).replace(",", ""))
        except Exception:
            pass
        try:
            el = self._page.locator('.current-price, .bid-price, .asset-price')
            if await el.count() > 0:
                txt = await el.first.inner_text()
                return float(txt.replace(',', '').strip())
        except Exception:
            pass
        return None
