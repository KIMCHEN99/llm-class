// 정답(gold) 생성: Python 파이프라인과 별개로, 원본 JSON을 단순 필터로 직접 계산한다.
// 사용: node eval/build_gold.mjs  →  eval/questions.json
import {readFileSync,writeFileSync} from 'node:fs';
const read=p=>JSON.parse(readFileSync(new URL(p,import.meta.url),'utf8'));
const cards=read('../data/cards.json').cards, owned=new Map(read('../data/sample_collection.json').owned.map(r=>[r.card_id,r.quantity]));
const rules=new Map(read('../data/rules.json').map(r=>[r.id,r]));
const items=read('./questions.src.json').map((item,i)=>{
 const out={id:'Q'+String(i+1).padStart(2,'0'),...item};
 if(item.f){
  const rows=cards.filter(c=>(!item.f.character||c.characters.includes(item.f.character))&&(!item.f.product||c.product===item.f.product)
   &&(!item.f.rarity||c.rarity.toUpperCase()===item.f.rarity)&&(item.f.parallel===undefined||c.parallel===item.f.parallel)
   &&(item.f.ownership!=='owned'||(owned.get(c.id)??0)>0)&&(item.f.ownership!=='missing'||!(owned.get(c.id)>0))&&(item.f.ownership!=='duplicate'||(owned.get(c.id)??0)>=2));
  out.count=rows.length;
 }
 if(item.numbers)out.count=cards.filter(c=>item.numbers.map(n=>n.toUpperCase()).includes(c.number.toUpperCase())).length;
 if(item.doc)out.required=item.facts??rules.get(item.doc).required_terms; // facts: 공식 원문에서 고른 핵심 사실 (필수 단어가 없는 문서용)
 return out;
});
writeFileSync(new URL('./questions.json',import.meta.url),JSON.stringify(items,null,1)+'\n');
console.log(items.length,'questions', items.filter(i=>i.count!==undefined).map(i=>i.id+'='+i.count).join(' '));
