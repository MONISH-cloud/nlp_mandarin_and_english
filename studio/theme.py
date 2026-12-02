"""Look of the studio page: one calm, high-contrast style for both languages, in light and dark mode."""
import gradio as gr

THEME = gr.themes.Base(
    primary_hue="indigo", secondary_hue="slate", neutral_hue="slate", radius_size="lg",
    font=["-apple-system", "BlinkMacSystemFont", "Segoe UI", "PingFang SC", "Helvetica Neue", "sans-serif"],
).set(
    body_background_fill="#f6f7f9", body_background_fill_dark="#0e1015",
    block_background_fill="#ffffff", block_background_fill_dark="#16191f",
    button_primary_background_fill="#4338ca", button_primary_background_fill_hover="#3730a3",
    button_primary_background_fill_dark="#4f46e5", button_primary_background_fill_hover_dark="#6366f1",
    button_primary_text_color="#ffffff",
    body_text_color_subdued="#566074", body_text_color_subdued_dark="#a7b0bf",
    block_label_text_color="#374151", block_label_text_color_dark="#d1d5db",
)

CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important; padding: 0 20px 48px !important;}
footer {display: none !important;}
.s-bare {padding: 0 !important; margin: 0 !important; border: none !important; background: transparent !important;
  min-height: 0 !important; box-shadow: none !important;}
.s-bare .html-container {padding: 0 !important;}

/* top bar */
.s-top {display:flex; align-items:center; gap:12px; padding: 18px 0 16px; border-bottom: 1px solid var(--border-color-primary);}
.s-logo {width: 36px; height: 36px; border-radius: 10px; background: #4338ca; display:flex; align-items:center; justify-content:center; gap:2px;}
.s-logo i {width: 3px; border-radius: 3px; background: #fff;}
.s-logo i:nth-child(1), .s-logo i:nth-child(5) {height: 7px;} .s-logo i:nth-child(2), .s-logo i:nth-child(4) {height: 13px;}
.s-logo i:nth-child(3) {height: 20px;}
.s-brand {font-size: 17px; font-weight: 700; letter-spacing: -0.01em; color: var(--body-text-color);}
.s-brand span {font-weight: 500; color: var(--body-text-color-subdued);}
.s-crumb {margin-left:auto; font-size: 12px; font-weight: 600; padding: 5px 12px; border-radius: 999px;
  border: 1px solid var(--border-color-primary); color: var(--body-text-color); background: var(--block-background-fill);}

/* language choice */
.s-hero {text-align:center; padding: 40px 0 14px;}
.s-hero h1 {font-size: 36px; font-weight: 700; letter-spacing: -0.025em; margin: 0 0 8px; color: var(--body-text-color);}
.s-hero p {font-size: 16px; margin: 0; color: var(--body-text-color-subdued);}
.s-pick {gap: 20px !important; align-items: stretch !important;}
.s-pickcol {border: 1px solid var(--border-color-primary); border-radius: 18px; background: var(--block-background-fill);
  padding: 26px !important; gap: 18px !important; box-shadow: 0 1px 2px rgba(15,23,42,.05);
  transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease;}
.s-pickcol:hover {border-color: #6366f1; box-shadow: 0 12px 32px rgba(67,56,202,.12); transform: translateY(-2px);}
.s-pickcol > .block.s-bare {flex-grow: 1 !important;}
.s-pickcol > button {flex: 0 0 46px !important; margin-top: auto !important;}
.s-badge {width: 56px; height: 56px; border-radius: 15px; display:flex; align-items:center; justify-content:center;
  font-size: 23px; font-weight: 700; color: #fff; background: linear-gradient(135deg, #4338ca, #6d28d9); flex: none;}
.s-badge.small {width: 44px; height: 44px; border-radius: 12px; font-size: 18px;}
.s-choice h2 {font-size: 23px; font-weight: 700; margin: 16px 0 6px; color: var(--body-text-color);}
.s-choice p {margin: 0; font-size: 14px; line-height: 1.55; min-height: 3.1em; color: var(--body-text-color-subdued);}
.s-flow {display:flex; flex-wrap:wrap; gap: 6px; margin: 16px 0;}
.s-flow span {font-size: 12px; padding: 3px 9px; border-radius: 7px; background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary); color: var(--body-text-color);}
.s-checks {list-style: none; margin: 0 !important; padding: 4px 0 0 !important; border-top: 1px solid var(--border-color-primary);}
.s-checks li {display:flex; align-items:center; gap: 9px; margin: 0 !important; padding: 7px 0 0; font-size: 13px; color: var(--body-text-color);}
.s-checks i {width: 8px; height: 8px; border-radius: 50%; flex: none; background: #16a34a;}
.s-checks li.warn i {background: #d97706;} .s-checks li.bad i {background: #dc2626;}
.s-checks em {margin-left:auto; font-style: normal; font-size: 12px; text-align:right; color: var(--body-text-color-subdued);}

/* workspace */
.s-back {align-self: flex-start; margin-top: 14px !important; width: auto !important; flex-grow: 0 !important;}
.s-wshead {display:flex; gap:14px; align-items:center; padding: 4px 0 2px;}
.s-wshead h2 {margin:0; font-size: 24px; font-weight: 700; color: var(--body-text-color);}
.s-wshead p {margin: 2px 0 0; font-size: 14px; color: var(--body-text-color-subdued);}
.s-notice {margin-top: 12px; padding: 10px 14px; border-radius: 12px; font-size: 13px; line-height: 1.7;
  border: 1px solid rgba(217,119,6,.35); background: rgba(217,119,6,.08); color: var(--body-text-color);}
.s-main {gap: 22px !important; align-items: flex-start !important;}
.s-col {gap: 12px !important;}
.s-section {display:flex; align-items:center; gap:9px; font-size: 13px; font-weight: 700; color: var(--body-text-color);}
.s-section b {width: 22px; height: 22px; border-radius: 50%; display:flex; align-items:center; justify-content:center;
  font-size: 12px; background: #4338ca; color: #fff;}
.s-privacy {font-size: 12px; line-height: 1.5; color: var(--body-text-color-subdued);}

/* step tracker */
.s-track {border: 1px solid var(--border-color-primary); border-radius: 14px; background: var(--block-background-fill); padding: 14px 16px 10px;}
.s-track ol {list-style:none; margin:0 !important; padding:0 !important; display:grid; grid-template-columns: repeat(5, 1fr); gap: 10px;}
.s-track li {display:flex; gap:10px; align-items:flex-start; margin:0 !important; padding-top: 11px; border-top: 3px solid var(--border-color-primary);}
.s-track li b {width: 24px; height: 24px; border-radius: 50%; flex:none; display:flex; align-items:center; justify-content:center;
  font-size: 12px; border: 1.5px solid var(--border-color-primary); color: var(--body-text-color-subdued);}
.s-track li span {display:block; font-size: 13px; font-weight: 600; color: var(--body-text-color);}
.s-track li em {display:block; font-style:normal; font-size: 11.5px; line-height: 1.4; color: var(--body-text-color-subdued);}
.s-track li.done {border-top-color: #16a34a;} .s-track li.done b {background:#16a34a; border-color:#16a34a; color:#fff;}
.s-track li.run {border-top-color: #4f46e5;} .s-track li.run b {border: 2.5px solid rgba(99,102,241,.25); border-top-color:#4f46e5; animation: s-spin .8s linear infinite;}
.s-track li.fail {border-top-color: #dc2626;} .s-track li.fail b {background:#dc2626; border-color:#dc2626; color:#fff;}
.s-status {font-size: 12px; text-align:right; padding-top: 8px; color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums;}
@keyframes s-spin {to {transform: rotate(360deg);}}
@media (prefers-reduced-motion: reduce) {.s-track li.run b {animation: none;} .s-pickcol:hover {transform:none;}}

/* results */
.s-label {display:flex; justify-content:space-between; align-items:center; min-height: 24px; margin-bottom: 6px;
  font-size: 11px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: var(--body-text-color-subdued);}
.s-result, .s-card {border: 1px solid var(--border-color-primary); border-radius: 14px; background: var(--block-background-fill); padding: 16px 20px;}
.s-result {border-left: 4px solid #4f46e5; min-height: 108px;}
.s-result.empty {border-left-color: var(--border-color-primary);}
.s-text {font-size: 24px; font-weight: 600; line-height: 1.4; color: var(--body-text-color); overflow-wrap: anywhere;}
.s-text.zh {font-size: 26px; letter-spacing: .03em;}
.s-placeholder {font-size: 14px; color: var(--body-text-color-subdued);}
.s-copy {font-size: 11px; font-weight: 600; text-transform: none; letter-spacing: 0; cursor: pointer; padding: 3px 11px;
  border-radius: 7px; border: 1px solid var(--border-color-primary); background: transparent; color: var(--body-text-color);}
.s-copy:hover {border-color: #6366f1;}
.s-alert {border-radius: 12px; padding: 12px 16px; font-size: 13px; margin-bottom: 10px; color: var(--body-text-color);}
.s-alert b {display:block; margin-bottom: 2px;}
.s-alert.error {border: 1px solid rgba(220,38,38,.4); background: rgba(220,38,38,.08);}
.s-alert.note {border: 1px solid rgba(217,119,6,.35); background: rgba(217,119,6,.08);}
.s-card {margin-bottom: 12px;}
.s-metrics {display:flex; gap:30px; align-items:flex-end; flex-wrap:wrap; margin-bottom: 12px;}
.s-metrics b {display:block; font-size: 24px; line-height: 1.1; color: var(--body-text-color);}
.s-metrics span {font-size: 12px; color: var(--body-text-color-subdued);}
.s-verdict {margin-left:auto; font-size: 14px; font-weight: 600; color: #b45309;} .s-verdict.good {color: #16a34a;}
.s-diff {font-size: 16px; line-height: 1.9; padding-top: 10px; border-top: 1px solid var(--border-color-primary); color: var(--body-text-color);}
.s-bad {background: rgba(220,38,38,.12); color: #dc2626; border-radius: 4px; padding: 1px 5px;}
.s-miss {text-decoration: line-through; color: var(--body-text-color-subdued); padding: 1px 2px;}
.s-legend {display:flex; gap:14px; font-size:12px; margin-top: 8px;}
.s-table {width:100%; border-collapse: collapse; font-size: 14px; margin: 0 !important; border: none !important;}
.s-table tr, .s-table td {border: none !important; background: transparent !important;}
.s-table td {padding: 9px 10px 9px 0 !important; vertical-align: top; color: var(--body-text-color); border-top: 1px solid var(--border-color-primary) !important;}
.s-table tr:first-child td {border-top: none !important;}
.s-table td:first-child {font-weight: 600; width: 24%;}
.s-table td:last-child {text-align:right; font-size: 12px; width: 22%; padding-right: 0 !important; color: var(--body-text-color-subdued);}
.s-times {font-size: 12px; margin-top: 8px; padding-top: 10px; border-top: 1px solid var(--border-color-primary); color: var(--body-text-color-subdued);}

@media (max-width: 820px) {
  .s-track ol {grid-template-columns: 1fr;} .s-track li {border-top: none; padding-top: 0;}
  .s-hero h1 {font-size: 27px;}
}
"""

# copy buttons inside the result cards
HEAD = """<script>
document.addEventListener('click', function (e) {
  var b = e.target.closest && e.target.closest('.s-copy');
  if (!b) return;
  navigator.clipboard.writeText(b.getAttribute('data-copy')).then(function () {
    b.textContent = 'Copied'; setTimeout(function () { b.textContent = 'Copy'; }, 1400);
  });
});
</script>"""
