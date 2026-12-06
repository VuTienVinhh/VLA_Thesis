"""Apply the requested two-column view with an automatic original backup."""
from pathlib import Path

INDEX = Path.home() / 'Downloads/LightNav_Local_PC_v1/LightNav_Only/web/index.html'
MARKER = 'vla-two-column-view'
STYLE = '<style id="vla-two-column-view">\nmain > section:nth-child(2) { display: none !important; }\nmain { grid-template-columns: 1fr 1.25fr !important; }\nmain > .graph { grid-column: auto !important; max-width: none !important; }\n@media (max-width: 650px) { main { grid-template-columns: 1fr !important; } }\n</style>'
EMBED_MARKER = 'vla-embedded-view'
EMBED = '''<style id="vla-embedded-view">html.vla-embedded .controls { display: none !important; }</style>
<script>
if (window.self !== window.top && new URLSearchParams(window.location.search).get('view') === 'embedded') {
    document.documentElement.classList.add('vla-embedded');
}
</script>'''

def install():
    original = INDEX.read_text(encoding='utf-8')
    if not all(marker in original for marker in ('id="observation"', 'id="live"', 'class="controls"', '</head>')):
        raise RuntimeError('Unexpected LightNav page. Original file was preserved.')
    text = original.replace('1. Camera trực tiếp', 'Camera trực tiếp')
    text = text.replace('3. Hướng và đường dự đoán', 'Hướng và đường dự đoán')
    if MARKER not in text:
        text = text.replace('</head>', STYLE + '</head>', 1)
    if EMBED_MARKER not in text:
        text = text.replace('</head>', EMBED + '</head>', 1)
    if text == original:
        print('EMBEDDED_VIEW_ALREADY_INSTALLED', flush=True)
        return
    backup = INDEX.with_name('index.before_waypoint_control.html')
    if not backup.exists():
        backup.write_text(original, encoding='utf-8')
    updated = INDEX.with_suffix('.html.tmp')
    updated.write_text(text, encoding='utf-8')
    updated.replace(INDEX)
    print('EMBEDDED_VIEW_INSTALLED', flush=True)

if __name__ == '__main__':
    install()
