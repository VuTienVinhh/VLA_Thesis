"""Apply the Final English Dark Obsidian two-column observer view with automatic backup."""
from __future__ import annotations

from pathlib import Path
import re

INDEX = Path.home() / 'Downloads/LightNav_Local_PC_v1/LightNav_Only/web/index.html'
OBSIDIAN_START = '<!-- VLA_OBSIDIAN_START -->'
OBSIDIAN_END = '<!-- VLA_OBSIDIAN_END -->'
MARKER = 'vla-two-column-view'
EMBED_MARKER = 'vla-embedded-view'
THEME_MARKER = 'vla-obsidian-theme'

OBSIDIAN_BUNDLE = r'''<!-- VLA_OBSIDIAN_START -->
<style id="vla-two-column-view">
main > section:nth-child(2) { display: none !important; }
main { grid-template-columns: 1fr 1.25fr !important; }
main > .graph { grid-column: auto !important; max-width: none !important; }
@media (max-width: 760px) { main { grid-template-columns: 1fr !important; } }
</style>
<style id="vla-embedded-view">
html.vla-embedded .controls { display: none !important; }
</style>
<style id="vla-obsidian-theme">
:root {
  --vla-bg: #060714;
  --vla-surface: rgba(15, 23, 42, 0.72);
  --vla-surface-strong: rgba(15, 23, 42, 0.9);
  --vla-border: rgba(148, 163, 184, 0.16);
  --vla-border-hi: rgba(148, 163, 184, 0.28);
  --vla-text: #f1f5f9;
  --vla-muted: #94a3b8;
  --vla-blue: #3b82f6;
  --vla-indigo: #4f46e5;
  --vla-green: #10b981;
  --vla-amber: #f59e0b;
}
*, *::before, *::after { box-sizing: border-box; }
html, body {
  min-height: 100%;
  margin: 0;
  color: var(--vla-text) !important;
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
  background-color: var(--vla-bg) !important;
  background-image:
    radial-gradient(640px circle at 10% -8%, rgba(59, 130, 246, 0.2), rgba(79, 70, 229, 0.09) 42%, transparent 72%),
    radial-gradient(480px circle at 92% 6%, rgba(79, 70, 229, 0.1), transparent 65%),
    linear-gradient(rgba(255, 255, 255, 0.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255, 255, 255, 0.035) 1px, transparent 1px) !important;
  background-size: 100% 100%, 100% 100%, 32px 32px, 32px 32px !important;
  background-attachment: fixed !important;
  -webkit-font-smoothing: antialiased;
}
body {
  padding: 12px 16px 16px !important;
}
body > * {
  max-width: min(1480px, 96%) !important;
  margin-left: auto !important;
  margin-right: auto !important;
}
header, .vla-obs-header {
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 12px !important;
  flex-wrap: wrap !important;
  margin: 0 auto 12px auto !important;
  padding: 10px 14px !important;
  border-radius: 14px !important;
  background: var(--vla-surface) !important;
  border: 1px solid var(--vla-border) !important;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
}
.vla-obs-title-group {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.vla-obs-eyebrow {
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: #93c5fd;
  line-height: 1.2;
}
.vla-obs-title {
  margin: 0 !important;
  font-size: 17px !important;
  font-weight: 700 !important;
  letter-spacing: -0.015em;
  color: #f8fafc !important;
  line-height: 1.25;
}
.vla-obs-badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  background: rgba(30, 41, 59, 0.78);
  border: 1px solid var(--vla-border-hi);
  color: #cbd5e1;
  white-space: nowrap;
}
.vla-obs-badge.active {
  background: rgba(16, 185, 129, 0.14);
  border-color: rgba(16, 185, 129, 0.38);
  color: #6ee7b7;
}
.vla-obs-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--vla-amber);
  box-shadow: 0 0 8px rgba(245, 158, 11, 0.7);
  flex: 0 0 auto;
}
.vla-obs-badge.active .vla-obs-dot {
  background: var(--vla-green);
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.75);
}
main {
  display: grid !important;
  gap: 12px !important;
  align-items: stretch !important;
}
main > section, .card, .graph, .log-card {
  background: var(--vla-surface) !important;
  border: 1px solid var(--vla-border) !important;
  border-radius: 16px !important;
  padding: 12px 14px !important;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.36) !important;
  color: var(--vla-text) !important;
}
main > section h2, main > section h3, .card h2, .graph h2 {
  display: flex !important;
  align-items: center !important;
  gap: 8px !important;
  margin: 0 0 8px 0 !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em;
  color: #f8fafc !important;
}
svg.vla-ico {
  width: 16px;
  height: 16px;
  color: #60a5fa;
  flex: 0 0 auto;
}
#live, main img, main canvas, main svg:not(.vla-ico) {
  border-radius: 12px;
  border: 1px solid rgba(148, 163, 184, 0.16);
  background: rgba(2, 6, 23, 0.78);
}
select, button {
  background: rgba(30, 41, 59, 0.78);
  color: #e2e8f0;
  border: 1px solid var(--vla-border-hi);
  border-radius: 8px;
}
p, small, figcaption, .hint, .note, .meta, .status, .legend {
  color: var(--vla-muted) !important;
}
[data-vla-hidden="1"] {
  display: none !important;
}
.vla-obs-footer {
  margin: 12px 0 0 0 !important;
  padding: 8px 4px 0 4px !important;
  font-size: 11.5px !important;
  letter-spacing: 0.03em;
  color: #64748b !important;
  text-align: center;
}
</style>
<script id="vla-obsidian-i18n">
(function() {
  if (window.self !== window.top && new URLSearchParams(window.location.search).get('view') === 'embedded') {
    document.documentElement.classList.add('vla-embedded');
  }

  var FOOTER_TEXT = 'LightNav-0 VLA Navigation Console \u00b7 Dual-Rate Host Telemetry';
  var CAM_SVG = '<svg class="vla-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>';
  var TRAJ_SVG = '<svg class="vla-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>';

  // Helper/debug blocks to suppress completely (DOM and Canvas)
  var HIDE_HELPER_RE = /\u0110\u1ecdc \u0111\u01a1n gi\u1ea3n|Camera thay \u0111\u1ed5i li\u00ean t\u1ee5c|M\u0169i t\u00ean gi\u1eef l\u1ea1i trong l\u00fac AI/i;
  var HIDE_GAUGE_SUB_RE = /Chuy\u1ec3n g\u00f3c.*d\u1ec5 nh\u00ecn|0[,.]2\s*s.*d\u1ec5 nh\u00ecn/i;
  var FOOTER_DISCLAIMER_RE = /Ch\u1ea1y suy lu\u1eadn LightNav|Ctrl\+C.*terminal/i;

  var PHRASE_MAP = [
    [/LightNav \u0111ang ch\u1ea1y\s*[\u2014\u2013-]\s*m\u0169i t\u00ean chuy\u1ec3n g\u00f3c m\u01b0\u1ee3t/gi, 'LightNav active \u2014 smoothed heading vector'],
    [/LightNav \u0111ang ch\u1ea1y/gi, 'LightNav active'],
    [/m\u0169i t\u00ean chuy\u1ec3n g\u00f3c m\u01b0\u1ee3t/gi, 'smoothed heading vector'],
    [/LightNav\s*[\u2014\u2013-]\s*m\u0169i t\u00ean li\u00ean t\u1ee5c/gi, 'Real-Time VLA Navigation Monitor'],
    [/1\.\s*Camera tr\u1ef1c ti\u1ebfp/gi, 'Live Monocular Camera'],
    [/Camera tr\u1ef1c ti\u1ebfp/gi, 'Live Monocular Camera'],
    [/3\.\s*H\u01b0\u1edbng v\u00e0 \u0111\u01b0\u1eddng d\u1ef1 \u0111o\u00e1n/gi, 'Predicted Heading & SE(2) Trajectory'],
    [/H\u01b0\u1edbng v\u00e0 \u0111\u01b0\u1eddng d\u1ef1 \u0111o\u00e1n/gi, 'Predicted Heading & SE(2) Trajectory'],
    [/AI \u0111ang Standby/gi, 'AI Standby'],
    [/AI \u0111ang t\u1ea1m d\u1eebng/gi, 'AI Standby'],
    [/AI t\u1ea1m d\u1eebng/gi, 'AI Standby'],
    [/AI \u0111ang ch\u1ea1y/gi, 'AI Active'],
    [/\u0110\u00e3 d\u1eebng AI/gi, 'AI Standby'],
    [/Ch\u01b0a b\u1eaft \u0111\u1ea7u AI/gi, 'AI Idle'],
    [/Ch\u01b0a ch\u1ea1y AI/gi, 'AI Idle'],
    [/\u0110\u1ee3i LightNav|Ch\u1edd LightNav/gi, 'Standby'],
    [/\u0110ang ch\u1edd AI|\u0110ang ch\u1edd k\u1ebft qu\u1ea3/gi, 'Waiting for AI'],
    [/\u0110ang suy lu\u1eadn/gi, 'Inferring...'],
    [/\u0110ang t\u1ea3i m\u00f4 h\u00ecnh|\u0110ang n\u1ea1p m\u00f4 h\u00ecnh/gi, 'Loading model...'],
    [/\u0110ang kh\u1edfi \u0111\u1ed9ng/gi, 'Starting...'],
    [/K\u1ebft qu\u1ea3 c\u0169|k\u1ebft qu\u1ea3 \u0111\u00e3 c\u0169/gi, 'Stale prediction'],
    [/Ch\u01b0a c\u00f3 k\u1ebft qu\u1ea3|Ch\u01b0a c\u00f3 d\u1eef li\u1ec7u/gi, 'No prediction yet'],
    [/Ch\u01b0a c\u00f3 \u1ea3nh/gi, 'No camera frame'],
    [/M\u1ea5t camera/gi, 'Camera lost'],
    [/L\u1ed7i camera/gi, 'Camera error'],
    [/(\d+(?:[.,]\d+)?)\s*k\u1ebft qu\u1ea3\/s/gi, '$1 Hz'],
    [/k\u1ebft qu\u1ea3\/s/gi, 'Hz'],
    [/\u0110\u00e3 l\u01b0u\s+(\d+)\s*k\u1ebft qu\u1ea3/gi, '$1 predictions'],
    [/\u1ea2nh m\u1edbi t\u1eeb Pi,\s*m\u1ee5c ti\u00eau hi\u1ec3n th\u1ecb\s*10\s*FPS\.?/gi, 'Live stream from Raspberry Pi (10 FPS target)'],
    [/\u1ea2nh tr\u1ef1c ti\u1ebfp/gi, 'Frame'],
    [/Tu\u1ed5i \u1ea3nh:/gi, 'Latency:'],
    [/Tu\u1ed5i k\u1ebft qu\u1ea3:/gi, 'Prediction age:'],
    [/Th\u1eddi gian suy lu\u1eadn:|Suy lu\u1eadn:/gi, 'Inference:'],
    [/Ph\u1ea1m vi/gi, 'Range'],
    [/G\u00f3c g\u1ed1c waypoint \u0111\u1ea7u:/gi, 'Initial Waypoint Heading:'],
    [/H\u01b0\u1edbng waypoint \u0111\u1ea7u(?:\s*ti\u00ean)?/gi, 'Initial Waypoint Heading'],
    [/G\u00f3c h\u01b0\u1edbng ban \u0111\u1ea7u/gi, 'Initial Waypoint Heading'],
    [/H\u01b0\u1edbng d\u1ef1 \u0111o\u00e1n/gi, 'Initial Waypoint Heading'],
    [/\u0110\u01af\u1edcNG G\u1ed0C LIGHTNAV\s*[\u2022\u00b7\u2014\u2013-]\s*\u0110\u01a0N V\u1eca M\u00c9T/gi, 'LIGHTNAV SE(2) TRAJECTORY \u00b7 METERS'],
    [/Qu\u1ef9 \u0111\u1ea1o waypoint(?:\s*\(m\))?/gi, 'LIGHTNAV SE(2) TRAJECTORY \u00b7 METERS'],
    [/\u0110\u01b0\u1eddng \u0111i d\u1ef1 \u0111o\u00e1n(?:\s*\(m\))?/gi, 'LIGHTNAV SE(2) TRAJECTORY \u00b7 METERS'],
    [/\u0110\u01b0\u1eddng d\u1ef1 \u0111o\u00e1n(?:\s*\(m\))?/gi, 'LIGHTNAV SE(2) TRAJECTORY \u00b7 METERS'],
    [/Robot \u1edf ch\u1ea5m tr\u1eafng\s*[\u00b7\u2022\u2014\u2013-]\s*Tr\u1ee5c c\u1ed1 \u0111\u1ecbnh/gi, 'Robot origin (white dot) \u00b7 Ego-centric frame'],
    [/\+\s*tr\u01b0\u1edbc/gi, '+ Forward'],
    [/\+\s*tr\u00e1i/gi, '+ Left'],
    [/sau\s*[\u2212\u2013-]/gi, 'Rear \u2212'],
    [/ph\u1ea3i\s*[\u2212\u2013-]/gi, 'Right \u2212'],
    [/Ti\u1ebfn th\u1eb3ng|\u0110i th\u1eb3ng|Ph\u00eda tr\u01b0\u1edbc|Tr\u01b0\u1edbc m\u1eb7t/gi, 'FORWARD'],
    [/B\u00ean tr\u00e1i\s*\(\+\)|Tr\u00e1i\s*\(\+\)/gi, 'Left (+)'],
    [/B\u00ean ph\u1ea3i\s*\([\u2212\u2013-]\)|Ph\u1ea3i\s*\([\u2212\u2013-]\)/gi, 'Right (\u2212)'],
    [/^\s*Tr\u00e1i\s*$/i, 'Left (+)'],
    [/^\s*Ph\u1ea3i\s*$/i, 'Right (\u2212)'],
    [/^\s*Log Active\s*$/i, 'Session Telemetry'],
    [/\u0110ang ghi log/gi, 'Session Telemetry'],
    [/\u1ea2nh,\s*k\u1ebft qu\u1ea3 g\u1ed1c v\u00e0 log t\u1ef1 l\u01b0u li\u00ean t\u1ee5c trong:?/gi, 'Recording session directory:'],
    [/\u0110\u00e1nh d\u1ea5u l\u00fac c\u00f3 v\u1ea5n \u0111\u1ec1/gi, 'Flag Event'],
    [/\u0110\u00e3 \u0111\u00e1nh d\u1ea5u/gi, 'Event flagged'],
    [/S\u1eb5n s\u00e0ng/gi, 'Ready'],
    [/\u0110ang ch\u1edd|Ch\u1edd l\u1ec7nh|T\u1ea1m d\u1eebng|\u0110\u00e3 d\u1eebng/gi, 'Standby'],
    [/\u0110ang ch\u1ea1y/gi, 'Active'],
    [/L\u1ed7i/gi, 'Error']
  ];

  var EMOJI_RE = /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\uFE0F]/gu;

  function normalizeEn(text) {
    if (typeof text !== 'string' || !text) return text == null ? '' : String(text);
    if (HIDE_GAUGE_SUB_RE.test(text)) return '';
    if (FOOTER_DISCLAIMER_RE.test(text)) return FOOTER_TEXT;
    var out = text.replace(EMOJI_RE, '');
    for (var i = 0; i < PHRASE_MAP.length; i++) {
      out = out.replace(PHRASE_MAP[i][0], PHRASE_MAP[i][1]);
    }
    return out;
  }

  // Synchronous pre-render textContent & innerText hooks (zero DOM observer, zero flicker)
  var tcDesc = Object.getOwnPropertyDescriptor(Node.prototype, 'textContent');
  if (tcDesc && tcDesc.set && tcDesc.get) {
    Object.defineProperty(Node.prototype, 'textContent', {
      configurable: true,
      enumerable: tcDesc.enumerable,
      get: function() { return tcDesc.get.call(this); },
      set: function(val) {
        if (this.nodeName === 'SCRIPT' || this.nodeName === 'STYLE') {
          return tcDesc.set.call(this, val);
        }
        var next = normalizeEn(val == null ? '' : String(val));
        if (tcDesc.get.call(this) === next) return;
        return tcDesc.set.call(this, next);
      }
    });
  }

  var itDesc = typeof HTMLElement !== 'undefined' ? Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'innerText') : null;
  if (itDesc && itDesc.set && itDesc.get) {
    Object.defineProperty(HTMLElement.prototype, 'innerText', {
      configurable: true,
      enumerable: itDesc.enumerable,
      get: function() { return itDesc.get.call(this); },
      set: function(val) {
        if (this.nodeName === 'SCRIPT' || this.nodeName === 'STYLE') {
          return itDesc.set.call(this, val);
        }
        var next = normalizeEn(val == null ? '' : String(val));
        if (itDesc.get.call(this) === next) return;
        return itDesc.set.call(this, next);
      }
    });
  }

  // Synchronous HTML5 canvas text hook (heading gauge & SE(2) trajectory labels)
  var COMPASS_IDLE_RE = /^\s*(?:\u0110\u1ee3i LightNav|Ch\u1edd LightNav)\s*$/i;
  function shrinkCanvasFont(ctx) {
    var f = ctx.font || '';
    var m = f.match(/(\d+(?:\.\d+)?)px/);
    if (!m) return;
    var px = Math.max(11, Math.round(parseFloat(m[1]) * 0.78));
    ctx.font = f.replace(/(\d+(?:\.\d+)?)px/, px + 'px');
  }
  if (typeof CanvasRenderingContext2D !== 'undefined') {
    var origFill = CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText = function(text, x, y, maxWidth) {
      var raw = String(text);
      var mapped = normalizeEn(raw);
      if (!mapped) return;
      if (COMPASS_IDLE_RE.test(raw)) {
        this.save();
        shrinkCanvasFont(this);
        var r = arguments.length >= 4 ? origFill.call(this, mapped, x, y, maxWidth) : origFill.call(this, mapped, x, y);
        this.restore();
        return r;
      }
      return arguments.length >= 4 ? origFill.call(this, mapped, x, y, maxWidth) : origFill.call(this, mapped, x, y);
    };
    var origStroke = CanvasRenderingContext2D.prototype.strokeText;
    CanvasRenderingContext2D.prototype.strokeText = function(text, x, y, maxWidth) {
      var raw = String(text);
      var mapped = normalizeEn(raw);
      if (!mapped) return;
      if (COMPASS_IDLE_RE.test(raw)) {
        this.save();
        shrinkCanvasFont(this);
        var r = arguments.length >= 4 ? origStroke.call(this, mapped, x, y, maxWidth) : origStroke.call(this, mapped, x, y);
        this.restore();
        return r;
      }
      return arguments.length >= 4 ? origStroke.call(this, mapped, x, y, maxWidth) : origStroke.call(this, mapped, x, y);
    };
  }

  var lastBadgeActive = null;
  function updateBadge(isActive) {
    if (lastBadgeActive === isActive) return;
    var badge = document.getElementById('vlaObsBadge');
    if (!badge) return;
    lastBadgeActive = isActive;
    badge.className = 'vla-obs-badge' + (isActive ? ' active' : '');
    var txt = badge.querySelector('.vla-obs-badge-text');
    var label = isActive ? 'ACTIVE NAVIGATION' : 'OBSERVER MODE \u00b7 STANDBY';
    if (txt && txt.textContent !== label) txt.textContent = label;
  }

  // Piggyback on the page's own /api/state polling without adding any timer or request
  if (typeof window.fetch === 'function') {
    var origFetch = window.fetch;
    window.fetch = function(input, init) {
      var url = typeof input === 'string' ? input : (input && input.url ? input.url : '');
      var p = origFetch.apply(this, arguments);
      if (url.indexOf('/api/state') !== -1) {
        p.then(function(resp) {
          try {
            resp.clone().json().then(function(data) {
              updateBadge(!!(data && data.running));
            }).catch(function() {});
          } catch (e) {}
        }).catch(function() {});
      }
      return p;
    };
  }

  function hasMediaDescendant(el) {
    return !!(el && el.querySelector && el.querySelector('img, canvas, video, svg, section, main'));
  }

  // One-time initial DOM setup on load (no timers, no DOM observer)
  function initStaticDomOnce() {
    document.title = 'Real-Time VLA Navigation Monitor';
    if (!document.getElementById('vlaObsHeader')) {
      var h1 = document.querySelector('header h1, h1');
      var container = (h1 && h1.closest('header')) || document.querySelector('header');
      var wrapper = document.createElement('div');
      wrapper.id = 'vlaObsHeader';
      wrapper.className = 'vla-obs-header';
      wrapper.innerHTML =
        '<div class="vla-obs-title-group">' +
          '<span class="vla-obs-eyebrow">ONBOARD MONOCULAR RGB \u00b7 LIGHTNAV-0 SE(2) TELEMETRY</span>' +
          '<h1 class="vla-obs-title">Real-Time VLA Navigation Monitor</h1>' +
        '</div>' +
        '<span id="vlaObsBadge" class="vla-obs-badge"><span class="vla-obs-dot"></span><span class="vla-obs-badge-text">OBSERVER MODE \u00b7 STANDBY</span></span>';
      if (container) {
        container.replaceWith(wrapper);
      } else if (h1) {
        h1.replaceWith(wrapper);
      } else if (document.body) {
        document.body.insertBefore(wrapper, document.body.firstChild);
      }
    }

    var headings = document.querySelectorAll('main section h2, main section h3, .card h2, .graph h2');
    headings.forEach(function(h) {
      var txt = normalizeEn(h.textContent || '').trim();
      if (/Live Monocular Camera/i.test(txt)) {
        h.innerHTML = CAM_SVG + '<span>Live Monocular Camera</span>';
      } else if (/Predicted Heading/i.test(txt)) {
        h.innerHTML = TRAJ_SVG + '<span>Predicted Heading &amp; SE(2) Trajectory</span>';
      }
    });

    var blocks = document.querySelectorAll('footer, p, div, small, figcaption, h3, h4, strong, aside, li');
    blocks.forEach(function(el) {
      if (el.id === 'vlaObsHeader' || el.closest('#vlaObsHeader')) return;
      if (hasMediaDescendant(el)) return;
      var raw = (el.textContent || '').trim();
      if (!raw) return;
      if (HIDE_HELPER_RE.test(raw) || HIDE_GAUGE_SUB_RE.test(raw)) {
        el.setAttribute('data-vla-hidden', '1');
        var parent = el.parentElement;
        if (parent && parent.tagName === 'DIV' && !hasMediaDescendant(parent)) {
          var parentTxt = (parent.textContent || '').trim();
          if (HIDE_HELPER_RE.test(parentTxt) && parent.children.length <= 5) {
            parent.setAttribute('data-vla-hidden', '1');
          }
        }
        return;
      }
      if (FOOTER_DISCLAIMER_RE.test(raw)) {
        el.textContent = FOOTER_TEXT;
        el.classList.add('vla-obs-footer');
      }
    });

    var walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, null, false);
    var node;
    while ((node = walker.nextNode())) {
      var parent = node.parentNode;
      if (!parent) continue;
      var tag = parent.nodeName;
      if (tag === 'SCRIPT' || tag === 'STYLE') continue;
      var before = node.nodeValue;
      var after = normalizeEn(before);
      if (after !== before) {
        node.nodeValue = after;
      }
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initStaticDomOnce, { once: true });
  } else {
    initStaticDomOnce();
  }
})();
</script>
<!-- VLA_OBSIDIAN_END -->'''

_LEGACY_BLOCK_RES = (
    re.compile(r'<!-- VLA_OBSIDIAN_START -->.*?<!-- VLA_OBSIDIAN_END -->\s*', re.DOTALL),
    re.compile(r'<style id="vla-two-column-view">.*?</style>\s*', re.DOTALL),
    re.compile(r'<style id="vla-embedded-view">.*?</style>\s*<script>.*?vla-embedded.*?</script>\s*', re.DOTALL),
)


def patch_html(original: str) -> str:
    """Return the Final English Dark Obsidian patched HTML for LightNav_Only/web/index.html."""
    if not all(marker in original for marker in ('id="observation"', 'id="live"', 'class="controls"', '</head>')):
        raise RuntimeError('Unexpected LightNav page. Original file was preserved.')

    text = original
    for pattern in _LEGACY_BLOCK_RES:
        text = pattern.sub('', text)

    static_replacements = (
        ('LightNav \u2014 m\u0169i t\u00ean li\u00ean t\u1ee5c', 'Real-Time VLA Navigation Monitor'),
        ('LightNav - m\u0169i t\u00ean li\u00ean t\u1ee5c', 'Real-Time VLA Navigation Monitor'),
        ('1. Camera tr\u1ef1c ti\u1ebfp', 'Live Monocular Camera'),
        ('Camera tr\u1ef1c ti\u1ebfp', 'Live Monocular Camera'),
        ('3. H\u01b0\u1edbng v\u00e0 \u0111\u01b0\u1eddng d\u1ef1 \u0111o\u00e1n', 'Predicted Heading & SE(2) Trajectory'),
        ('H\u01b0\u1edbng v\u00e0 \u0111\u01b0\u1eddng d\u1ef1 \u0111o\u00e1n', 'Predicted Heading & SE(2) Trajectory'),
        ('\u1ea2nh m\u1edbi t\u1eeb Pi, m\u1ee5c ti\u00eau hi\u1ec3n th\u1ecb 10 FPS.', 'Live stream from Raspberry Pi (10 FPS target)'),
        ('\u0110\u00e1nh d\u1ea5u l\u00fac c\u00f3 v\u1ea5n \u0111\u1ec1', 'Flag Event'),
        ('\u1ea2nh, k\u1ebft qu\u1ea3 g\u1ed1c v\u00e0 log t\u1ef1 l\u01b0u li\u00ean t\u1ee5c trong:', 'Recording session directory:'),
    )
    for old, new in static_replacements:
        text = text.replace(old, new)

    text = text.replace('</head>', OBSIDIAN_BUNDLE + '\n</head>', 1)
    return text


def install(index_path: Path | None = None):
    target = Path(index_path) if index_path is not None else INDEX
    original = target.read_text(encoding='utf-8')
    text = patch_html(original)
    if text == original:
        print('EMBEDDED_VIEW_ALREADY_INSTALLED', flush=True)
        return
    backup = target.with_name('index.before_waypoint_control.html')
    if not backup.exists():
        backup.write_text(original, encoding='utf-8')
    updated = target.with_suffix('.html.tmp')
    updated.write_text(text, encoding='utf-8')
    updated.replace(target)
    print('EMBEDDED_VIEW_INSTALLED', flush=True)


if __name__ == '__main__':
    install()
