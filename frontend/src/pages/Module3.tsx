import {useState} from 'react'
import {request} from '../services/api'
import './module3.css'

type Material = {id:string;filename:string;status:string}
type Row = {filename:string;location:string;text:string;_id:string;score?:number}
type Draft = {title:string;body:string;sources:Row[];missing:string[]}
const defaults = {grade:'',subject:'',chapter:'',query:'',size:256,overlap:40,k:5,
  mode:'hybrid',minutes:45,count:5,difficulty:'medium',kind:'MCQ'}

function post(path:string, data:unknown){
  return request<any>('/module3/'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})
}

export default function Module3({materials,back}:{materials:Material[];back:()=>void}){
  const [ids,select]=useState<string[]>([])
  const [p,set]=useState(defaults)
  const [rows,show]=useState<Row[]>([])
  const [draft,edit]=useState<Draft>()
  const [history,list]=useState<Draft[]>([])
  const [message,tell]=useState('')
  const [labels,label]=useState('')
  const [report,reportSet]=useState<({mode:string}&Partial<Record<'hit'|'mrr'|'ndcg'|'recall'|'ms',number>>)[]>([])
  const [busy,lock]=useState(false)
  function field(key:keyof typeof defaults,label:string,options?:string[]){
    const value=p[key]
    function change(v:string){set({...p,[key]:typeof value==='number'?Number(v):v})}
    return <label>{label}{options?<select value={value} onChange={e=>change(e.target.value)}>
      {options.map(v=><option key={v}>{v}</option>)}</select>:
      <input type={typeof value==='number'?'number':'text'} value={value} onChange={e=>change(e.target.value)}/>}</label>
  }
  async function run(action:string){
    lock(true);tell('Working on '+action+'...')
    try{
      if(action==='evaluate') reportSet(await post('evaluate',{ids,k:p.k,cases:JSON.parse(labels)}))
      else if(action==='history') list(await request<Draft[]>('/module3/history'))
      else if(action==='save') await post('save',draft)
      else {
        if(!ids.length) throw Error('Select a ready material first.')
        const payload={...p,ids}
        if(action==='index'){
          const all:Row[]=[]
          for(const id of ids) all.push(...await post('index/'+id,p))
          show(all);tell(all.length+' passages indexed.');return
        }
        if(!p.query.trim()) throw Error('Enter a topic first.')
        if(action==='search'){
          const found=await post('search',payload)
          show(found);tell(found.length+' matches');return
        }
        const {output,sources,missing}=await post('create/'+action,payload)
        const {items,...info}=output
        const intro=Object.entries(info).map(([k,v])=>k.toUpperCase()+'  '+v)
        const body=[...intro,...items.map((x:any,i:number)=>
          (i+1)+'. '+(x.question??x.activity+' ('+x.minutes+' min)')+' ['+x.source+']\n'+
          (x.instruction??[...x.choices,'Answer: '+x.answer,x.explanation].join('\n'))+'\n"'+x.quote+'"'
        )].join('\n\n')
        edit({title:action+' / '+p.query,body,sources,missing})
      }
      tell(action==='save'?'Draft saved.':'Done.')
    }catch(e){tell(String(e))}finally{lock(false)}
  }
  function passages(data:Row[]){
    return data.map((r,i)=><details key={r._id} >
      <summary>[{i+1}] {r.filename} / {r.location} {r.score?.toFixed(4)}</summary>
      <small>{r._id}</small><p>{r.text}</p></details>)
  }
  return <div className="studio">
    <header><div><span className="eyebrow">MODULE 03 / TEACHER WORKSPACE</span>
      <h1>Lesson <em>studio</em></h1></div><button onClick={back}>Upload in Module 1</button></header>
    <fieldset disabled={busy}>
      <article className="panel"><h2>01 / Build your library</h2>
        <p>Select materials and index them once. Repeat after correcting text.</p>
        {materials.filter(m=>m.status==='done').map(m=><label key={m.id}>
          <input type="checkbox" checked={ids.includes(m.id)} onChange={e=>select(e.target.checked?[...ids,m.id]:ids.filter(id=>id!==m.id))}/>{m.filename}</label>)}
        <div className="fields">{field('grade','Grade')}{field('subject','Subject')}{field('chapter','Chapter')}
          {field('size','Tokens (32-480)')}{field('overlap','Overlap')}</div>
        <button onClick={()=>run('index')}>Index selected</button>
      </article>
      <article className="panel"><h2>02 / Find evidence</h2>
        <textarea placeholder="Syllabus topics, one per line" value={p.query} onChange={e=>set({...p,query:e.target.value})}/>
        <div className="fields">{field('mode','Search',['hybrid','dense','bm25','tfidf'])}{field('k','Top K (1-15)')}</div>
        <button onClick={()=>run('search')}>Search sources</button>
        <div className="results">{passages(rows)}</div>
      </article>
      <article className="panel"><h2>03 / Create teaching materials</h2>
        <div className="fields">{field('minutes','Lesson minutes')}{field('count','Questions (1-15)')}
          {field('kind','Format',['MCQ','True/False','Short answer','Fill in the blank'])}
          {field('difficulty','Difficulty',['easy','medium','hard'])}</div>
        <button onClick={()=>run('lesson')}>Create lesson</button> <button onClick={()=>run('quiz')}>Create quiz</button>
        <button className="secondary" onClick={()=>run('history')}>Saved drafts</button>
        {history.map((d,i)=><p key={i}><button className="secondary" onClick={()=>edit(d)}>{d.title}</button></p>)}
      </article>
      <article className="panel"><h2>04 / Retrieval lab</h2>
        <p>Expand search results for IDs. Label relevant passages for each test query as JSON. Index rows measure recall against exact search.</p>
        <textarea value={labels} onChange={e=>label(e.target.value)} placeholder={'{"question":["passage-id"]}'}/>
        <button onClick={()=>run('evaluate')}>Benchmark at K = {p.k}</button>
        <div className="table-wrap"><table><thead><tr>{['Method','Hit','MRR','NDCG','Recall','ms'].map(h=><th key={h}>{h}</th>)}</tr></thead>
          <tbody>{report.map(r=><tr key={r.mode}><td>{r.mode}</td>{(['hit','mrr','ndcg','recall','ms'] as const).map(h=><td key={h}>{r[h]?.toFixed(3)??'-'}</td>)}</tr>)}</tbody>
        </table></div>
      </article>
    </fieldset>
    <p role="status">{message}</p>
    {draft&&<article className="panel"><h2>{draft.title}</h2>
      {!!draft.missing.length&&<p>Missing evidence for {draft.missing.join(', ')}</p>}
      <textarea rows={18} value={draft.body} onChange={e=>edit({...draft,body:e.target.value})}/>
      <pre>{draft.body}</pre>
      <button disabled={busy} onClick={()=>run('save')}>Save draft</button> <button onClick={()=>window.print()}>Print</button>
      <h3>Check the numbered sources before use</h3>{passages(draft.sources)}
    </article>}
  </div>
}
