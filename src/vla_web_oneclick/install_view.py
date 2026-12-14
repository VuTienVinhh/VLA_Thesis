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
  padding: 16px 18px 20px !important;
}
header, .vla-obs-header {
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 12px !important;
  flex-wrap: wrap !important;
  margin: 0 0 14px 0 !important;
  padding: 12px 16px !important;
  border-radius: 14px !important;
  background: var(--vla-surface) !important;
  border: 1px solid var(--vla-border) !important;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
}
.vla-obs-title-group {
  display: flex;
  flex-direction: column;
  gap: 3px;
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
  font-size: 18px !important;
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
  gap: 14px !important;
  align-items: stretch !important;
}
main > section, .card, .graph {
  background: var(--vla-surface) !important;
  border: 1px solid var(--vla-border) !important;
  border-radius: 16px !important;
  padding: 14px 16px !important;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.36) !important;
  color: var(--vla-text) !important;
}
main > section h2, main > section h3, .card h2, .graph h2 {
  display: flex !important;
  align-items: center !important;
  gap: 8px !important;
  margin: 0 0 10px 0 !important;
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
p, small, figcaption, .hint, .note, .meta, .status, .legend {
  color: var(--vla-muted) !important;
}
.vla-tech-note {
  margin: 10px 0 0 0 !important;
  padding-top: 8px !important;
  border-top: 1px solid rgba(148, 163, 184, 0.12) !important;
  font-size: 12px !important;
  line-height: 1.45 !important;
  color: var(--vla-muted) !important;
}
</style>
<script id="vla-obsidian-i18n">
(function() {
  if (window.self !== window.top && new URLSearchParams(window.location.search).get('view') === 'embedded') {
    document.documentElement.classList.add('vla-embedded');
  }

  var TECH_CAPTION = 'Monocular RGB-to-SE(2) heading and local waypoint projection (robot frame: +X forward, +Y left).';
  var CAM_SVG = '<svg class="vla-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>';
  var TRAJ_SVG = '<svg class="vla-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>';

  var PHRASE_MAP = [
    [/LightNav\s*[—–-]\s*mũi tên liên tục/gi, 'Real-Time VLA Navigation Monitor'],
    [/1\.\s*Camera trực tiếp/gi, 'Live Monocular Camera'],
    [/Camera trực tiếp/gi, 'Live Monocular Camera'],
    [/3\.\s*Hướng và đường dự đoán/gi, 'Predicted Heading & SE(2) Trajectory'],
    [/Hướng và đường dự đoán/gi, 'Predicted Heading & SE(2) Trajectory'],
    [/Hướng waypoint đầu(?:\s*tiên)?/gi, 'Initial Waypoint Heading'],
    [/Góc hướng ban đầu/gi, 'Initial Waypoint Heading'],
    [/Hướng dự đoán/gi, 'Initial Waypoint Heading'],
    [/Quỹ đạo waypoint(?:\s*\(m\))?/gi, 'LOCAL SE(2) WAYPOINT PATH (m)'],
    [/Đường đi dự đoán(?:\s*\(m\))?/gi, 'LOCAL SE(2) WAYPOINT PATH (m)'],
    [/Đường dự đoán(?:\s*\(m\))?/gi, 'LOCAL SE(2) WAYPOINT PATH (m)'],
    [/Tiến thẳng|Đi thẳng|Phía trước|Trước mặt/gi, 'FORWARD'],
    [/Bên trái\s*\(\+\)|Trái\s*\(\+\)/gi, 'Left (+)'],
    [/Bên phải\s*\(-\)|Phải\s*\(-\)/gi, 'Right (-)'],
    [/^\s*Trái\s*$/i, 'Left (+)'],
    [/^\s*Phải\s*$/i, 'Right (-)'],
    [/Đang chờ|Chờ lệnh|Tạm dừng/gi, 'Standby'],
    [/Đang chạy/gi, 'Active']
  ];

  var EMOJI_RE = /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\uFE0F]/gu;

  function translateText(str) {
    if (typeof str !== 'string' || !str) return str;
    var out = str.replace(EMOJI_RE, '');
    for (var i = 0; i < PHRASE_MAP.length; i++) {
      out = out.replace(PHRASE_MAP[i][0], PHRASE_MAP[i][1]);
    }
    return out;
  }

  // Translate labels drawn directly onto HTML5 canvases (heading dial & SE(2) plot)
  if (typeof CanvasRenderingContext2D !== 'undefined') {
    var origFill = CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText = function(text, x, y, maxWidth) {
      var mapped = translateText(String(text));
      return arguments.length >= 4 ? origFill.call(this, mapped, x, y, maxWidth) : origFill.call(this, mapped, x, y);
    };
    var origStroke = CanvasRenderingContext2D.prototype.strokeText;
    CanvasRenderingContext2D.prototype.strokeText = function(text, x, y, maxWidth) {
      var mapped = translateText(String(text));
      return arguments.length >= 4 ? origStroke.call(this, mapped, x, y, maxWidth) : origStroke.call(this, mapped, x, y);
    };
  }

  function updateBadge(isActive) {
    var badge = document.getElementById('vlaObsBadge');
    if (!badge) return;
    badge.className = 'vla-obs-badge' + (isActive ? ' active' : '');
    var txt = badge.querySelector('.vla-obs-badge-text');
    if (txt) txt.textContent = isActive ? 'ACTIVE NAVIGATION' : 'OBSERVER MODE · STANDBY';
  }

  // Piggyback on the page's own /api/state polling without adding extra requests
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

  function upgradeHeader() {
    document.title = 'Real-Time VLA Navigation Monitor';
    if (document.getElementById('vlaObsHeader')) return;
    var h1 = document.querySelector('header h1, h1');
    var container = (h1 && h1.closest('header')) || document.querySelector('header');
    var wrapper = document.createElement('div');
    wrapper.id = 'vlaObsHeader';
    wrapper.className = 'vla-obs-header';
    wrapper.innerHTML =
      '<div class="vla-obs-title-group">' +
        '<span class="vla-obs-eyebrow">ONBOARD MONOCULAR RGB · LIGHTNAV-0 SE(2) TELEMETRY</span>' +
        '<h1 class="vla-obs-title">Real-Time VLA Navigation Monitor</h1>' +
      '</div>' +
      '<span id="vlaObsBadge" class="vla-obs-badge"><span class="vla-obs-dot"></span><span class="vla-obs-badge-text">OBSERVER MODE · STANDBY</span></span>';
    if (container) {
      container.replaceWith(wrapper);
    } else if (h1) {
      h1.replaceWith(wrapper);
    } else if (document.body) {
      document.body.insertBefore(wrapper, document.body.firstChild);
    }
  }

  function upgradeCardsAndText() {
    // Decorate card headings with inline SVG icons
    var headings = document.querySelectorAll('main section h2, main section h3, .card h2, .graph h2');
    headings.forEach(function(h) {
      if (h.dataset.vlaUpgraded === '1') return;
      var txt = translateText(h.textContent || '').trim();
      if (/Live Monocular Camera/i.test(txt)) {
        h.innerHTML = CAM_SVG + '<span>Live Monocular Camera</span>';
        h.dataset.vlaUpgraded = '1';
      } else if (/Predicted Heading/i.test(txt)) {
        h.innerHTML = TRAJ_SVG + '<span>Predicted Heading &amp; SE(2) Trajectory</span>';
        h.dataset.vlaUpgraded = '1';
      }
    });

    // Replace verbose "Đọc đơn giản" helper paragraphs with concise English technical caption
    var blocks = document.querySelectorAll('p, div, small, figcaption');
    blocks.forEach(function(el) {
      if (el.children.length > 2) return;
      var raw = el.textContent || '';
      if (/Đọc đơn giản/i.test(raw)) {
        el.textContent = TECH_CAPTION;
        el.classList.add('vla-tech-note');
      }
    });

    // Translate remaining DOM and inline SVG text nodes
    var walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, null, false);
    var node;
    while ((node = walker.nextNode())) {
      var parent = node.parentNode;
      if (!parent) continue;
      var tag = parent.nodeName;
      if (tag === 'SCRIPT' || tag === 'STYLE') continue;
      var before = node.nodeValue;
      var after = translateText(before);
      if (after !== before) {
        node.nodeValue = after;
      }
    }
  }

  var scheduled = false;
  function applyAll() {
    scheduled = false;
    upgradeHeader();
    upgradeCardsAndText();
  }

  function startObserver() {
    applyAll();
    if (typeof MutationObserver !== 'undefined' && document.body) {
      var obs = new MutationObserver(function() {
        if (!scheduled) {
          scheduled = true;
          setTimeout(applyAll, 30);
        }
      });
      obs.observe(document.body, { childList: true, subtree: true, characterData: true });
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', startObserver);
  } else {
    startObserver();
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
        ('LightNav — mũi tên liên tục', 'Real-Time VLA Navigation Monitor'),
        ('LightNav - mũi tên liên tục', 'Real-Time VLA Navigation Monitor'),
        ('1. Camera trực tiếp', 'Live Monocular Camera'),
        ('Camera trực tiếp', 'Live Monocular Camera'),
        ('3. Hướng và đường dự đoán', 'Predicted Heading & SE(2) Trajectory'),
        ('Hướng và đường dự đoán', 'Predicted Heading & SE(2) Trajectory'),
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
