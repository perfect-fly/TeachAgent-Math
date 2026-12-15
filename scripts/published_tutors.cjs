// Runs the two original R lm() expressions with base R I/O, then OATutor's JS update.
const fs=require('node:fs'), path=require('node:path'),crypto=require('node:crypto');
const dir=path.resolve(process.argv[2]);
const {WebR}=require(path.join(dir,'runtime','node_modules','webr'));
// Node on Windows accepts file URLs for dynamic ESM imports; fix the temporary WebR loader only.
if(process.platform==='win32'){
 const fn=path.join(dir,'runtime/node_modules/webr/dist/webr-worker.js');
 const src=fs.readFileSync(fn,'utf8');
 const patched=src.replace('await import((await import("path")).default.resolve(e))','await import((await import("url")).pathToFileURL((await import("path")).default.resolve(e)).href)');
 if(src!==patched) fs.writeFileSync(fn,patched);
}
async function main(){
 const src=fs.readFileSync(path.join(dir,'main_regressions','main_analysis.R'),'utf8');
 const file=fs.readFileSync(path.join(dir,'main_regressions','final_data.csv'));
 const raw=fs.readFileSync(path.join(dir,'src/models/BKT/BKT-brain.js'));
 const sha=d=>crypto.createHash('sha256').update(d).digest('hex');
 if(sha(src)!=='cc4b648ab969789e5590983f7e4f8fdcf5d83916957716df8f8bbb29d1d5449c'||sha(raw)!=='4c1f100642b93127c0a30644600363587438b5ba7308ef3ae8d36bc52a06a53c'||sha(file)!=='430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a') throw Error('source mismatch');
 const {default:update} = await import('data:text/javascript;base64,'+raw.toString('base64'));
 let bkt=[];
 for (let row=0;row<256;row++){
  const m={probMastery:.35,probSlip:.10,probGuess:.25,probTransit:.12};
  let p=[];
  for (let i=0;i<8;i++){update(m,Boolean((row>>i)&1));p.push(m.probMastery);}
  bkt.push(p);
 }
 const r=new WebR({interactive:false});
 await r.init();
 try{
  await r.FS.writeFile('/home/web_user/final_data.csv',new Uint8Array(file));
  const init=src.slice(src.indexOf('df <- df['),src.indexOf('reg2 <- lm('));
  const fit2=src.slice(src.indexOf('reg2 <- lm('),src.indexOf('se2 <-'));
  const fit3=src.slice(src.indexOf('reg3 <- lm('),src.indexOf('se3 <-'));
  const cmd='df <- read.csv("final_data.csv", check.names=FALSE, na.strings=c("NA",""))\n'+init+fit2+fit3;
  await r.evalRVoid(cmd);
  const out={version:await r.evalRString('R.version.string'),cmd,bkt};
  for (const key of ['reg2','reg3']){
   const v=await r.evalR('c(nobs('+key+'),coef('+key+')[2:4],summary('+key+')$r.squared,summary('+key+')$adj.r.squared)');
   out[key]=await v.toArray();
  }
  fs.writeFileSync(path.join(dir,'published_runs.json'),JSON.stringify(out));
  console.log(out.version,out.reg2,out.reg3);
 }finally{r.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});
