// Recorded from the repository's 4x4 MaxCut GIF. Each pair encodes the
// partition and firing cells, starting with bit 0 in the upper left.
const frames = [
  [51431, 0],
  [32965, 24370],
  [42437, 42368],
  [42439, 45058],
  [42455, 3089],
  [42387, 42581],
  [42386, 73],
  [42386, 20521],
  [42390, 34823],
  [42134, 34113],
  [42134, 16641],
  [42134, 1],
  [42134, 19280],
  [42134, 60776],
  [42134, 8329],
  [42390, 49462],
  [42390, 259],
  [42388, 7],
  [42372, 39963],
  [42405, 417],
];
const byId = id => document.getElementById(id);
const slider = byId('step');
const play = byId('play');
const last = frames.length - 1;
let timer;

function render(step) {
  const [state, firing] = frames[step];
  const bit = i => (state >> i) & 1;
  let edges = '', nodes = '', score = 0;
  for (let i = 0; i < 16; i++) {
    const x = 25 + (i % 4) * 90;
    const y = 25 + Math.floor(i / 4) * 90;
    for (const offset of [1, 4]) {
      if ((offset === 1 && i % 4 === 3) || i + offset >= 16) continue;
      const cut = bit(i) !== bit(i + offset);
      if (cut) score++;
      const style = cut ? 'stroke="#3054cb" stroke-width="5"'
        : 'stroke="#8394b1" stroke-width="3" stroke-dasharray="7 5"';
      edges += `<path d="M${x} ${y}${offset === 1 ? 'h90' : 'v90'}" ${style}/>`;
    }
    const center = `cx="${x}" cy="${y}"`;
    if ((firing >> i) & 1) {
      nodes += `<circle ${center} r="22" fill="none" stroke="#ee7028" stroke-width="3"/>`;
    }
    nodes += `<circle ${center} r="15" fill="${bit(i) ? '#3054cb' : 'white'}" stroke="#142d69" stroke-width="3"/>`;
  }
  byId('grid').innerHTML = edges + nodes;
  byId('score').textContent = score;
  slider.value = step;
  byId('counter').textContent = `Step ${String(step).padStart(2, '0')} / ${last}`;
  byId('back').disabled = step === 0;
  byId('next').disabled = step === last;
}

function playback(active) {
  clearInterval(timer);
  timer = undefined;
  play.setAttribute('aria-label', active ? 'Pause rollout' : 'Play rollout');
  const path = active ? 'M5 3h5v18H5zM14 3h5v18h-5z' : 'M6 3L21 12 6 21Z';
  play.innerHTML = `<svg width="18" viewBox="0 0 24 24" fill="currentColor"><path d="${path}"/></svg>`;
  if (active) {
    if (+slider.value === last) render(0);
    timer = setInterval(() => {
      render(+slider.value + 1);
      if (+slider.value === last) playback(false);
    }, 850);
  }
}
function seek(step) {
  playback(false);
  render(step);
}
slider.oninput = () => seek(+slider.value);
byId('back').onclick = () => seek(+slider.value - 1);
byId('next').onclick = () => seek(+slider.value + 1);
play.onclick = () => playback(timer === undefined);
render(0);
playback(!matchMedia('(prefers-reduced-motion: reduce)').matches);

byId('copy').onclick = async function () {
  const code = document.querySelector('code');
  try {
    await navigator.clipboard.writeText(code.textContent);
    this.textContent = 'Copied!';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    this.textContent = document.execCommand('copy') ? 'Copied!' : 'Selected for copying';
  }
  setTimeout(() => { this.textContent = 'Copy citation'; }, 2500);
};
