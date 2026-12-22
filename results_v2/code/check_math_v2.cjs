const fs = require('fs');
const path = require('path');
const extension = path.join(process.env.USERPROFILE, '.vscode/extensions/jithurjacob.nbpreviewer-1.2.2');
const { JSDOM } = require(extension + '/node_modules/jsdom');
const renderer = require(extension + '/src/notebookjs');
const katex = require(extension + '/static/katex.min.js');
const notebook = JSON.parse(fs.readFileSync('notebooks/03_Federated_Training_V2.ipynb', 'utf8'));
let expressions = 0;
for (const cell of notebook.cells) {
  if (cell.cell_type !== 'markdown') continue;
  const source = cell.source.join('');
  if (/[\x00-\x09\x0b-\x1f]/.test(source)) throw Error('Control character in Markdown');
  for (const match of source.matchAll(/\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g)) {
    katex.renderToString(match[1] || match[2], {throwOnError: true, displayMode: !!match[1]});
    expressions++;
  }
}
const dom = new JSDOM('<!DOCTYPE html><body>'+renderer.parse(notebook).render().outerHTML+'</body>', {runScripts:'outside-only'});
dom.window.eval(fs.readFileSync(extension+'/static/katex.min.js','utf8'));
dom.window.eval(fs.readFileSync(extension+'/static/auto-render.min.js','utf8'));
const errors=[];
dom.window.renderMathInElement(dom.window.document.body, {
  delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],
  errorCallback:(message,error)=>errors.push({message,error:String(error)})
});
const rendered=dom.window.document.querySelectorAll('.katex').length;
if (errors.length || rendered !== expressions) throw Error(JSON.stringify({expressions,rendered,errors}));
const report={status:'PASS',engine:'KaTeX '+katex.version,expressions,rendered,errors,
  notebook:'notebooks/03_Federated_Training_V2.ipynb'};
fs.writeFileSync('results_v2/reports/math_rendering_validation_v2.json',JSON.stringify(report,null,2));
console.log(JSON.stringify(report,null,2));
