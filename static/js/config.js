// ════════════════════════════════════════════════════════════
//  CONSTANTS
// ════════════════════════════════════════════════════════════
const API  = '';          // same origin as the page, so any port works
const DIMS = 16;
const COL  = { cs:'#6aa3bd', math:'#9b8bc4', food:'#c9a06a', sports:'#7fae87', doc:'#7fae87', default:'#767e8d' };
const DIM_COL = ['#6aa3bd','#6aa3bd','#6aa3bd','#6aa3bd','#9b8bc4','#9b8bc4','#9b8bc4','#9b8bc4',
                 '#c9a06a','#c9a06a','#c9a06a','#c9a06a','#7fae87','#7fae87','#7fae87','#7fae87'];

// Text from users or the model must pass through this before going into innerHTML,
// otherwise something like <img onerror=...> in a document would run as code.
function esc(value) {
  return String(value).replace(/[&<>"']/g,
    c => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'})[c]);
}

// ════════════════════════════════════════════════════════════
//  STATE
// ════════════════════════════════════════════════════════════
let allItems = [], pcaPoints = [], hitIds = new Set(), queryPt = null;
let hoverItem = null, pulse = 0, selAlgo = 'hnsw', searchResults = [];
