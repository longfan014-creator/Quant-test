const $ = s => document.querySelector(s)
const view = $('#view')
const icons = {
  overview:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  crypto:'M6 3v4m0 10v4M3 7h6v10H3z M17 2v3m0 9v6m-3-15h6v9h-6z',
  etf:'M12 12l8-8 M21 12a9 9 0 1 1-9-9 M17 12a5 5 0 1 1-5-5',
  pit:'M2 12h5l3-9 4 18 3-9h5',
  journal:'M4 5a2 2 0 0 1 2-2h14v18H6a2 2 0 0 1-2-2z M4 19q0-2 2-2h14M9 7h7M9 11h5',
  time:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2',
  refresh:'M20 10a8 8 0 0 0-14-4L3 9m0-6v6h6 M4 14a8 8 0 0 0 14 4l3-3m0 6v-6h-6',
  sync:'M7 17H6a4 4 0 0 1-1-8 7 7 0 0 1 14-1 5 5 0 0 1-1 10h-1 M12 21V11m-4 4 4-4 4 4',
  wallet:'M20 8H5a2 2 0 0 1 0-4h13v4M3 6v12a2 2 0 0 0 2 2h15V8m0 4h-5v4h5',
  pnl:'M3 4v16h18 M7 14l4-5 4 3 6-7m-5 0h5v5',
  risk:'M12 2 4 5v6q0 7 8 11 8-4 8-11V5z M12 7v5m0 4v.1',
  link:'M10 13a5 5 0 0 0 7 0l3-3a5 5 0 0 0-7-7l-2 2 M14 11a5 5 0 0 0-7 0l-3 3a5 5 0 0 0 7 7l2-2',
  up:'M12 20V4m-7 7 7-7 7 7', down:'M12 4v16m-7-7 7 7 7-7',
  play:'M6 3v18l14-9z',chevron:'M6 9l6 6 6-6'
}
function icon(name,cls=''){
  return `<svg class="${cls}" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]}"/></svg>`
}
const tabs = {
  overview:['总览驾驶舱','组合总览','overview',overview],
  crypto:['永续 CTA K 线','永续 CTA','crypto/chart',cryptoChart],
  etf:['6-ETF 宏观雷达','6-ETF 宏观雷达','etf/radar',radar],
  pit:['A 股情绪 PIT','A 股情绪 PIT','sentiment/hithink',sentiment],
  journal:['每日复盘日志','每日复盘日志','journal',journal]
}
const blue='#1d4ed8', teal='#0d9488', purple='#8b5cf6', amber='#ed941c'
const palette=[blue,teal,purple,amber,'#e05587','#0891b2']
let up,down,western=localStorage.getItem('ql-colors')==='western'
let tab,data,symbol='BTCUSDT',period='全部',day,draft=false,requestId=0
const charts=[]
const esc = s => String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const fmt = (n,d=2) => n==null?'—':Number(n).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d})
const signed = (n,d=2) => (n>0?'+':'')+fmt(n,d)
const pct = (n,sign=false) => n==null?'—':(sign?signed:fmt)(100*n)+'%'
const money = n => n==null?'—':'¥'+fmt(n)
const trend = n => n>0?'up':n<0?'down':''
const time = t => t==null?'—':new Date((typeof t==='number'?t*1000:Date.parse(t))+28800000).toISOString().slice(0,16).replace('T',' ')
const key = (c,label) => `<span class="key" style="--c:${c}"><i></i>${label}</span>`
const labels = entries => `<div class="labels">${entries.map(([name,,color])=>key(color,name)).join('')}</div>`
const empty = label => `<div class="empty">${label}</div>`
function stamp(text){$('#stamp').innerHTML=icon('time')+esc(text)}
let toastTimer
function toast(text){
  const el=$('#toast')
  el.textContent=text
  el.hidden=false
  clearTimeout(toastTimer)
  toastTimer=setTimeout(()=>el.hidden=true,3500)
}
async function api(path,body){
  const r=await fetch('/api/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})
  const result=await r.json()
  if(!r.ok) throw new Error(result.detail||'本地服务不可用')
  return result
}
function dispose(){
  while(charts.length) charts.pop()()
}
function chart(id,rows,entries,{percent=false,dual=false,bar=false,area=false,precision=3,flow=false}={}){
  const el=$('#'+id)
  if(!rows.length){el.innerHTML=empty('暂无数据');return}
  const plot=echarts.init(el)
  const yAxis=(right=false)=>({
    type:'value',scale:!bar, min:bar||flow&&right?0:undefined,max:bar&&right?1:undefined,
    splitNumber:id==='ddPlot'?3:5,axisLine:{show:false},axisTick:{show:false},
    axisLabel:{color:'#64748b',formatter:n=>percent||bar&&right?fmt(n*100,1)+'%':fmt(n,bar||flow&&!right?0:precision)},
    splitLine:{show:!right,lineStyle:{color:'#eef2f6'}}
  })
  plot.setOption({
    animation:false,backgroundColor:'#ffffff',textStyle:{fontFamily:'Segoe UI, Microsoft YaHei, sans-serif'},
    grid:{top:17,left:4,right:17,bottom:8,containLabel:true},
    tooltip:{trigger:'axis',confine:true,renderMode:'richText',backgroundColor:'#fff',borderColor:'#e2e8f0',
      textStyle:{color:'#334155',fontSize:12},axisPointer:{type:'line',lineStyle:{color:'#94a3b8',type:'dashed'}}},
    xAxis:{type:'category',boundaryGap:bar||flow,data:rows.map(r=>r.date),axisLine:{show:false},axisTick:{show:false},
      axisLabel:{color:'#64748b',margin:12,formatter:v=>v.slice(5).replace('-','/'),hideOverlap:true}},
    yAxis:dual?[yAxis(),yAxis(true)]:yAxis(),
    series:entries.map(([name,field,color],i)=>{
      const column=bar&&i<3||flow&&i===1
      return {name,type:column?'bar':'line',data:rows.map(r=>r[field]),yAxisIndex:dual&&i===entries.length-1?1:0,
        barMaxWidth:24,showSymbol:rows.length<=12,symbol:'circle',symbolSize:i?5:7,
        itemStyle:{color,borderRadius:[4,4,0,0]},lineStyle:{width:i?2:2.8},z:i?3:5,
        tooltip:{valueFormatter:n=>percent||bar&&!column?pct(n):fmt(n,flow?3:column?0:precision)},
        areaStyle:area&&!i?{origin:percent?'end':'start',color:new echarts.graphic.LinearGradient(0,0,0,1,
          [{offset:0,color:color+'28'},{offset:1,color:color+'02'}])}:undefined}
    })
  })
  const observer=new ResizeObserver(()=>plot.resize())
  observer.observe(el)
  charts.push(()=>{observer.disconnect();plot.dispose()})
  return plot
}
function table(headers,rows){
  if(!rows.length) return empty('暂无记录')
  return `<div class="scroll"><table><thead><tr>${headers.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>
    ${rows.map(r=>'<tr>'+r.map(v=>`<td>${v}</td>`).join('')+'</tr>').join('')}</tbody></table></div>`
}
function kpi(title,value,detail,glyph,tint='',extra=''){
  return `<section class="card kpi"><div class="spread">${title}<span class="tile ${tint}">${icon(glyph)}</span></div>
    <div class="value">${value}</div><div class="detail">${detail}</div>${extra}</section>`
}
function spark(values,color){
  const a=values.filter(v=>v!=null)
  if(a.length<2)return ''
  const min=Math.min(...a),range=Math.max(...a)-min||1
  const points=a.map((v,i)=>`${1+i*98/(a.length-1)},${29-25*(v-min)/range}`).join(' ')
  return `<svg aria-hidden="true" class="spark" viewBox="0 0 100 34" preserveAspectRatio="none">
    <polygon fill="${color}" opacity=".08" points="1,34 ${points} 99,34"/>
    <polyline fill="none" stroke="${color}" stroke-width="1.8" stroke-linejoin="round" points="${points}"/></svg>`
}
function healthRow(title,status,detail,ok=true){
  return `<div class="row"><div class="spread"><h3>${title}</h3>
    <span class="status ${ok?'':'late'}"><i class="lamp ${ok?'':'warn'}"></i>${status}</span></div><p>${detail}</p></div>`
}
function overview({kpi:k,series,health:h,correlation:c,as_of}){
  stamp('账本截至 '+time(as_of))
  const last=series.at(-1)||{}, ths=h.hithink
  const proportion=k.cny?last.futures_usdt*last.fx/k.cny:null
  const leg=(name,color,amount,share)=>`<div><div class="spread">${key(color,name)}<strong>${pct(share)}</strong></div>
    <div class="amount">${money(amount)}</div></div>`
  const gate=h.gate_block
  const gateOK=!gate||time(gate.time).slice(0,10)<h.last_close
  const curves=[['组合净值','portfolio',blue],['永续 CTA','futures',teal],['6-ETF','etf',purple]]
  const samples=Array.from({length:30},(_,i)=>`<i class="${i<c.days?'filled':''}"></i>`).join('')
  view.innerHTML=`<div class="kpis">
    ${kpi('组合净值 · CNY',money(k.cny),'≈ $'+fmt(k.usd)+' USD','wallet','',spark(series.map(r=>r.cny),blue))}
    ${kpi('当日盈亏 · CNY',`<span class="${trend(k.pnl)}">${signed(k.pnl)}</span>`,
      `<span class="pill ${trend(k.change)}">${pct(k.change,true)}</span> 较日初`,'pnl','teal')}
    ${kpi('当前回撤',`<span class="${k.drawdown<=-.08?'warn':''}">${pct(k.drawdown)}</span>`,
      '<span class="risk">预警线 −8%<i></i>风控线 −12%</span>','risk','orange')}
    ${kpi('两腿相关性 · 30 日',fmt(c.value,3)+(c.reason?`<small>${c.reason}</small>`:''),
      `${c.days} / 30 天<span class="samples">${samples}</span>`,'link','purple')}
  </div>
  <div class="dashboard">
    <section class="card navCard">
      <div class="spread"><h2>净值走势</h2><div class="switch">${['近 7 日','近 30 日','全部'].map(p=>
        `<button class="${p===period?'selected':''}">${p}</button>`).join('')}</div></div>
      ${labels(curves)}<div class="chart" id="navPlot"></div>
      <div class="spread divider"><h3>水下回撤</h3><span class="info">相对各自历史高点</span></div>
      <div class="chart" id="ddPlot"></div>
    </section>
    <aside class="stack">
      <section class="card"><div class="spread"><h2>资金分布</h2><span class="muted">CNY</span></div>
        <div class="holdings"><div class="ring">
        <svg viewBox="0 0 120 120"><circle cx="60" cy="60" r="50" stroke="#e2e8f0" stroke-width="14" fill="none"/>
        ${proportion==null?'':[[teal,proportion,0],[purple,1-proportion,-proportion]].map(([color,p,o])=>
          `<circle cx="60" cy="60" r="50" fill="none" pathLength="100" stroke="${color}" stroke-width="14"
            stroke-dasharray="${Math.max(0,p*100-1)} 100" stroke-dashoffset="${o*100}"/>`).join('')}</svg>
        <strong>两腿资产</strong></div>
        <div class="legs">${leg('永续 CTA',teal,k.cny?last.futures_usdt*last.fx:null,proportion)}
        ${leg('6-ETF',purple,last.etf_cny,proportion==null?null:1-proportion)}</div></div>
        <div class="info divider" style="margin-bottom:0">1 USD ≈ ${fmt(last.fx,5)} CNY　·　${last.fx_source||''} ${last.fx_day||''}</div>
      </section>
      <section class="card health"><div class="spread"><h2>系统健康</h2>${icon('pit','muted')}</div>
        ${healthRow('永续 CTA',h.cursor?(h.liquidations?'发生强平':'运行正常'):'暂无游标',
          `游标 ${time(h.cursor)}　·　今日强平 ${h.liquidations} 笔`,h.cursor&&!h.liquidations)}
        ${healthRow('ETF 轮动',gateOK?'闸门通过':'闸门拦截',`收盘 ${h.last_close||'—'}　·　<span title="${esc(gate?.reason)}">上次拦截 ${gate?time(gate.time).slice(5,10):'无'}</span>`,gateOK)}
        ${healthRow('同花顺 PIT',ths.total&&ths.complete===ths.total?'采集完成':'待采集',
          `交易日 ${ths.session||'—'}　·　${ths.complete} / ${ths.total} 项完成`,ths.total&&ths.complete===ths.total)}
      </section>
    </aside>
  </div>`
  const rows=period==='全部'?series:series.slice(period==='近 7 日'?-7:-30)
  const nav=chart('navPlot',rows,curves,{area:true})
  const dd=chart('ddPlot',rows,curves.map(([n,k,c])=>[n,k+'_dd',c]),{area:true,percent:true})
  if(nav&&dd){
    const group=echarts.connect([nav,dd])
    charts.push(()=>echarts.disconnect(group))
  }
  document.querySelectorAll('.switch button').forEach(b=>b.onclick=()=>{period=b.textContent;render()})
}

function metrics(items){
  return `<div class="metrics">${items.map(([name,value,color=''])=>
    `<div><span>${name}</span><strong class="${color}">${value}</strong></div>`).join('')}</div>`
}
async function microPanel(code,candles){
  const panel=$('#micro'), toggle=$('#showProfile'), detail=$('#profilePrices')
  let m
  try{m=await api('crypto/microstructure?symbol='+encodeURIComponent(code))}
  catch{
    if(panel.isConnected){
      panel.innerHTML=empty('衍生品行情暂不可用，主图不受影响')
      detail.textContent='72h 成交分布暂缺'
    }
    return
  }
  // A symbol change, colour switch or navigation invalidates the old chart instance.
  if(!panel.isConnected||m.symbol!==code)return
  const profile=m.profile
  const status=k=>m.sources[k].status
  const cacheNote=k=>status(k)==='cached'?'缓存 '+time(m.sources[k].fetched_ms/1000):''
  if(profile){
    detail.textContent=`POC ${fmt(profile.poc)}　VAL ${fmt(profile.val)}　VAH ${fmt(profile.vah)}　·　15m 估算至 ${time(profile.end_ms/1000)} ${cacheNote('profile')}`
    const levels=[]
    toggle.disabled=!candles
    function show(){
      while(levels.length)candles.removePriceLine(levels.pop())
      if(!toggle.checked||!candles)return
      for(const [title,price] of [['POC',profile.poc],['VAH',profile.vah],['VAL',profile.val]]){
        const peak=title==='POC'
        levels.push(candles.createPriceLine({price,title,color:peak?'#c58b12':'rgba(137,150,173,.52)',
          lineWidth:peak?2:1,lineStyle:peak?LightweightCharts.LineStyle.Dashed:LightweightCharts.LineStyle.Solid,
          axisLabelVisible:peak}))
      }
    }
    toggle.onchange=()=>{localStorage.setItem('ql-profile',toggle.checked?'on':'off');show()}
    show()
  }else detail.textContent='72h 成交分布暂缺'
  const latest=k=>m[k]?.at(-1)
  const unit=code.replace('USDT','')
  const oi=latest('open_interest'), taker=latest('taker_ratio'), account=latest('account_ratio')
  const changes=m.oi_change_pct
  const chip=(name,k,value,when,cls='')=>`<div><span>${name}</span><strong class="${cls}">${value}</strong>
    <small>${cacheNote(k)||(when?time(when/1000):'暂无数据')}</small></div>`
  const period=14400000
  panel.innerHTML=`<div class="spread"><h2>衍生品情绪与筹码</h2><span class="info">${m.degraded?'部分行情使用缓存或暂缺':'近 30 根 · 4h'}　仅供观察</span></div>
    <div class="microStats">
      ${chip('OI 变化 · 4h','open_interest',pct(changes==null?null:changes/100,true),oi?.timestamp,trend(changes))}
      ${chip('主动买卖量比','taker_ratio',fmt(taker?.value,3),taker&&taker.timestamp+period)}
      ${chip('多空账户比','account_ratio',fmt(account?.value,3),account?.timestamp)}
    </div><div id="microPlot"></div>`
  const byTime=new Map()
  for(const [key,lag] of [['open_interest',0],['taker_ratio',period]]){
    for(const {timestamp,value} of m[key]||[]){
      const end=timestamp+lag
      if(!byTime.has(end))byTime.set(end,{date:time(end/1000)})
      byTime.get(end)[key]=value
    }
  }
  if(byTime.size){
    const entries=[['持仓量 · '+unit+'（左）','open_interest',blue],['主动买卖量比（右）','taker_ratio','#73c6ba']]
    $('#microPlot').insertAdjacentHTML('beforebegin',labels(entries))
    const periods=[...byTime].sort(([a],[b])=>a-b).slice(-30).map(([,row])=>row)
    chart('microPlot',periods,entries,{dual:true,flow:true,precision:2})
  }else $('#microPlot').innerHTML=empty('暂无可用的持仓量或主动成交数据')
}

function cryptoChart({candles:rows,observed_at,positions,position:p,cursor,markers,trades,funding}){
  stamp('持仓游标 '+time(cursor))
  const last=rows.at(-1)
  const stale=last&&last.time+14400<=Date.now()/1000&&!last.closed
  const behind=last&&Date.parse(cursor)/1000-last.time>14400
  const direction=q=>q>0?'多头':q<0?'空头':'空仓'
  const stopName=v=>({atr:'3×ATR',donchian:'Donchian 20',both:'两线重合'})[v.stop_source]||'—'
  const events={'fill:entry':'开仓','fill:rule_exit':'策略平仓','fill:mark_gap_exit':'缺口平仓','fill:liquidation':'强平'}
  view.innerHTML=`<div class="symbols">${Object.entries(positions).map(([s,v])=>
    `<button data-symbol="${s}" class="${s===symbol?'selected':''}"><strong>${s}</strong>
    <span class="pill ${trend(v.qty)}">${direction(v.qty)}</span><span class="detail">浮盈
    <b class="${trend(v.unrealized_pnl)}">${signed(v.unrealized_pnl)}</b>　距止损
    <b title="有效紧止损 ${fmt(v.effective_stop)} · ${stopName(v)}"
       class="${v.stop_buffer!=null&&v.stop_buffer<.01?'warn':''}">${pct(v.stop_buffer)}</b></span></button>`).join('')}</div>
    <section class="card"><div class="spread"><h2>${symbol}　<span class="muted">4h</span> <span class="badge">USD-M 永续</span></h2>
      <span class="info">${observed_at?'行情同步 '+time(observed_at)+'　·　':''}最近开盘 ${time(last?.time)}
      ${last&&!last.closed?'<span class="badge">'+(stale?'待更新收盘价':'未收盘快照')+'</span>':''}</span></div>
      ${behind?'<div class="notice">本地 K 线早于账本。缺口内仅标记真实成交，浮盈与止损缓冲按账本最近已收盘信号估算。</div>':''}
      ${stale?'<p class="notice">末根为上次同步时的盘中快照。运行每日同步可获取其收盘数据。</p>':''}
      <div id="ohlc" class="info"></div>
      <div class="profileRow"><label><input type="checkbox" id="showProfile" disabled
        ${localStorage.getItem('ql-profile')==='off'?'':'checked'}>72h POC / 价值区</label>
        <span class="info" id="profilePrices">正在读取 15m 估算值…</span></div>
      ${labels([['EMA 120',0,blue],['入场通道 42',0,'#94a3b8'],['退出通道 20',0,'#cbd5e1'],
        ...(p.qty?[['开仓均价',0,amber],['3×ATR 止损',0,'#dc2626'],['预估强平',0,purple]]:[])])}
      <div id="candles"></div>
      <div class="spread"><span class="info">距止损按信号收盘价计算，取 Donchian 20 与 3×ATR 中更紧的一条　·　预估强平含 1.5% 维持保证金和清算费</span>
      <a href="https://www.tradingview.com/" target="_blank" rel="noopener noreferrer" class="info">Lightweight Charts™ by TradingView</a></div>
      ${metrics([['信号收盘价',fmt(p.price)],['持仓数量',fmt(p.qty,5)],['开仓均价',fmt(p.entry_price)],
        ['3×ATR 移动止损',fmt(p.trailing_stop)],['Donchian 20 退出线',fmt(p.donchian_stop)],
        ['有效紧止损 · '+stopName(p),fmt(p.effective_stop),'warn'],['距止损',pct(p.stop_buffer)],
        ['预估强平',fmt(p.est_liquidation_price)],
        ['累计资金费',signed(funding),trend(funding)],['未实现盈亏',signed(p.unrealized_pnl),trend(p.unrealized_pnl)]])}
    </section><section id="micro" class="card" aria-live="polite"><h2>衍生品情绪与筹码</h2><div class="info">正在读取 4h 行情…</div></section>
    <section class="card"><div class="spread"><h2>成交流水</h2><span class="info">最近 30 笔 · USDT</span></div>
      ${table(['成交时间','操作','方向','数量','成交价','费用'],trades.map(t=>[time(t.time),events[t.event]||esc(t.event),
        `<b class="${trend(t.qty)}">${t.qty>0?'买入':'卖出'}</b>`,fmt(Math.abs(t.qty),5),fmt(t.price),fmt(t.fee,4)]))}</section>`
  document.querySelectorAll('[data-symbol]').forEach(b=>b.onclick=()=>{
    if(symbol!==b.dataset.symbol){symbol=b.dataset.symbol;load()}
  })
  if(!last){$('#candles').innerHTML=empty('暂无 4 小时永续行情，请运行每日同步');microPanel(symbol,null);return}
  const el=$('#candles'), L=LightweightCharts
  const plot=L.createChart(el,{
    autoSize:true,layout:{background:{color:'#fff'},textColor:'#475569'},
    grid:{vertLines:{color:'#eef2f6'},horzLines:{color:'#eef2f6'}},
    timeScale:{rightOffset:Math.ceil(85*rows.length/el.clientWidth),timeVisible:true,secondsVisible:false,borderColor:'#e2e8f0',tickMarkFormatter:t=>time(t).slice(5,16)},
    localization:{locale:'zh-CN',timeFormatter:time},
    rightPriceScale:{borderColor:'#e2e8f0',scaleMargins:{top:.09,bottom:.22}}
  })
  charts.push(()=>plot.remove())
  const candles=plot.addCandlestickSeries({upColor:up,downColor:down,wickUpColor:up,wickDownColor:down,borderVisible:false,
    priceLineVisible:false,lastValueVisible:false})
  candles.setData(rows)
  const volume=plot.addHistogramSeries({priceScaleId:'vol',priceFormat:{type:'volume'},priceLineVisible:false,lastValueVisible:false})
  volume.priceScale().applyOptions({scaleMargins:{top:.86,bottom:0}})
  volume.setData(rows.map(r=>({time:r.time,value:r.volume,color:(r.close>=r.open?up:down)+'66'})))
  const basic={priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false}
  for(const name of ['ema120','donchian_entry_high','donchian_entry_low','donchian_exit_high','donchian_exit_low']){
    const ema=name==='ema120'
    const line=plot.addLineSeries({...basic,color:ema?blue:name.includes('entry')?'#94a3b8':'#c1cbd9',
      lineWidth:ema?2:1,lineStyle:ema?0:L.LineStyle.Dashed})
    line.setData(rows.map(r=>r[name]==null?{time:r.time}:{time:r.time,value:r[name]}))
  }
  for(const [price,title,color,lineStyle] of [[p.entry_price,'均价',amber,0],[p.trailing_stop,p.stop_source==='donchian'?'3×ATR':'有效紧止损','#dc2626',2],
    [p.stop_source==='donchian'?p.effective_stop:null,'有效止损','#dc2626',1],
    [p.est_liquidation_price,'预估强平',purple,2]]){
    if(price!=null)candles.createPriceLine({price,title,color,lineStyle,lineWidth:2})
  }
  const stamps=new Set(rows.map(r=>r.time))
  const mapMarker=m=>({time:m.time,text:m.text,color:m.side==='buy'?up:down,
    position:m.side==='buy'?'belowBar':'aboveBar',shape:m.side==='buy'?'arrowUp':'arrowDown'})
  candles.setMarkers(markers.filter(m=>stamps.has(m.time)).map(mapMarker))
  const outside=markers.filter(m=>!stamps.has(m.time))
  if(outside.length){
    // Keep fills on their actual time/price even when the archive ends before the ledger.
    const fills=plot.addLineSeries({...basic,lineVisible:false,pointMarkersVisible:true,color:'#475569'})
    const points=new Map(outside.map(m=>[m.time,m.price]))
    for(let t=last.time+14400;t<outside.at(-1).time&&t<=last.time+14400*120;t+=14400){
      if(!points.has(t))points.set(t,null)
    }
    fills.setData([...points].sort((a,b)=>a[0]-b[0]).map(([time,value])=>value==null?{time}:{time,value}))
    fills.setMarkers(outside.map(mapMarker))
  }
  const info=r=>{
    $('#ohlc').textContent=r?`${time(r.time)}　永续　开 ${fmt(r.open)}　高 ${fmt(r.high)}　低 ${fmt(r.low)}　${r.closed?'收':'快照价'} ${fmt(r.close)}　量 ${fmt(r.volume)}`:'该时段未缓存 K 线'
  }
  info(last)
  plot.subscribeCrosshairMove(e=>info(e.time?rows.find(r=>r.time===e.time):last))
  plot.timeScale().fitContent()
  microPanel(symbol,candles)
}
function radar({assets,series,pending,as_of,last_close,days_remaining,equity}){
  stamp('信号截至 '+(as_of||'—'))
  const today=time(Date.now()/1000).slice(0,10)
  const countdown=days_remaining===0?(as_of===today?'今日调仓':as_of+' 调仓日'):`距下次调仓 ${days_remaining} 个交易日`
  const lines=assets.map((r,i)=>[r.name,r.symbol,palette[i]])
  view.innerHTML=`<section class="card"><div class="spread"><h2>轮动信号</h2>
    <span class="badge">${countdown}</span></div>
    ${metrics([['账本净值 · CNY',money(equity)],['最近记账',last_close||'—'],
       ['目标配置',assets.filter(a=>a.weight>0).map(a=>a.name+' '+pct(a.weight)).join('、')||'—'],
       [pending?.orders?.length?'待执行订单 · 下一交易日开盘':'待执行订单',
        pending?.orders?.map(([s,q])=>`${q>0?'买入':'卖出'} ${esc(s)} ${fmt(Math.abs(q),0)} 份`).join('、')||'暂无']])}
    ${table(['标的','收盘价','动量得分','MA60','均线偏离','20 日年化波动','目标权重','持仓份数','市值 · CNY'],
      assets.map(a=>[a.name+'<small>'+a.symbol+'</small>',fmt(a.close,3),
        `<b class="${trend(a.score)}">${signed(a.score,3)}</b>`,fmt(a.ma60,3),
        `<span class="${trend(a.deviation)}">${pct(a.deviation,true)}</span>`,pct(a.volatility),
        `<b class="${a.weight?'blue':'muted'}">${pct(a.weight)}</b>`,fmt(a.shares,0),fmt(a.value)]))}
     <p class="info divider">收盘价与市值采用原价，信号、均线与偏离度采用后复权价。表中显示实际年化波动率，策略评分时设 5% 下限。</p></section>
    <section class="card"><div class="spread"><h2>跨资产净值对比</h2><span class="info">近 ${series.length} 个交易日 · 起点 1.00</span></div>
    ${labels(lines)}<div id="etfPlot" class="chart"></div></section>`
  chart('etfPlot',series,lines)
}
function sentiment({session,pools,valuations,buys,sells}){
  stamp('交易日 '+(session||'—'))
  const mood=[['涨停','limit_up',up],['炸板','limit_break',amber],['跌停','limit_down',down],['封板率（右）','seal_rate',blue]]
  const prices=[['PE TTM','pe_ttm',blue],['PB MRQ（右）','pb_mrq',teal]]
  const ranks=(title,list)=>`<section class="card"><div class="spread"><h2>${title} Top 10</h2>
    <span class="info">单日榜 · 亿元</span></div>${table(['排名','证券代码','机构净买卖额'],list.map((v,i)=>
      [i+1,esc(v.symbol),`<strong class="${trend(v.net)}">${signed(v.net,4)}</strong>`]))}</section>`
  view.innerHTML=`<div class="grid"><section class="card"><div class="spread"><h2>涨跌停与封板率</h2>
    <span class="info">已采集 ${pools.length} / 20 日</span></div>${labels(mood)}<div class="chart" id="mood"></div></section>
    <section class="card"><div class="spread"><h2>全市场估值中位数</h2><span class="info">仅有效正值</span></div>
    ${labels(prices)}<div class="chart" id="prices"></div></section>
    ${ranks('机构净买入',buys)}${ranks('机构净卖出',sells)}</div>`
  chart('mood',pools,mood,{dual:true,bar:true})
  chart('prices',valuations,prices,{dual:true,precision:3})
}

function journal({entries}){
  stamp('共 '+entries.length+' 篇日报')
  const current=entries.find(r=>r.date===day)||entries[0]
  if(!current){view.innerHTML=empty('暂无日报，请先运行每日同步');return}
  day=current.date
  let score=current.discipline_score
  view.innerHTML=`<div class="grid notes"><aside class="card dates">${entries.map(r=>
    `<button data-day="${r.date}" class="${r.date===day?'selected':''}">${r.date}<small>${r.discipline_score?r.discipline_score+' / 5':'待复盘'}</small></button>`).join('')}</aside>
    <section class="card"><div class="spread"><h2>${day}　模拟盘日报</h2><span class="badge">自动生成 · 只读</span></div>
    <article class="brief">${esc(current.brief.replace(/^###.*\n/,'').trim()).replace(/\*\*([^*\n]+)\*\*/g,'<strong>$1</strong>')}</article>
    ${current.editable?`<form class="divider"><h2>5 分钟复盘</h2>
      <label>执行与滑点感受<input name="execution_note" maxlength="2000" value="${esc(current.execution_note)}" placeholder="记录成交、滑点或补账情况"></label>
      <div class="rating">心态与纪律打分　${[1,2,3,4,5].map(i=>`<button type="button" class="${score===i?'selected':''}">${i}</button>`).join('')} / 5</div>
      <label>一句话复盘<input name="summary" maxlength="2000" value="${esc(current.summary)}" placeholder="今天学到了什么？"></label>
      <div class="spread"><span class="info">仅更新当日三行手写内容</span><button class="primary" type="submit">保存复盘</button></div>
    </form>`:'<p class="notice">未识别标准复盘字段，已禁止写入。</p>'}</section></div>`
  document.querySelectorAll('[data-day]').forEach(b=>b.onclick=()=>{
    if(!discard())return
    day=b.dataset.day
    render()
  })
  const form=$('form')
  if(!form)return
  form.oninput=()=>draft=true
  const choices=document.querySelectorAll('.rating button')
  choices.forEach(b=>b.onclick=()=>{
    score=Number(b.textContent)
    choices.forEach(x=>x.classList.toggle('selected',x===b))
    draft=true
  })
  form.onsubmit=async e=>{
    e.preventDefault()
    if(!score)return toast('请先选择纪律评分')
    const body={date:day,discipline_score:score,...Object.fromEntries(new FormData(form))}
    const button=e.submitter
    button.disabled=true
    try{
      await api('journal/review',body)
      toast('已保存到 TRADING_JOURNAL.md')
      if(form.isConnected){draft=false;await load()}
    }catch(e){toast(e.message)}finally{button.disabled=false}
  }
}
function discard(){
  if(draft&&!confirm('复盘有未保存的修改，确定放弃吗？'))return false
  draft=false
  return true
}
function render(){
  dispose()
  tabs[tab][3](data)
}
async function load(){
  const id=++requestId
  tab=Object.hasOwn(tabs,location.hash.slice(1))?location.hash.slice(1):'overview'
  const [,title,path]=tabs[tab]
  $('h1').textContent=title
  document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+tab))
  $('#stamp').textContent=''
  dispose()
  data=null
  view.innerHTML=empty('正在读取本地数据…')
  try{
    const result=await api(path+(tab==='crypto'?'?symbol='+symbol:''))
    if(id!==requestId)return
    data=result
    render()
  }catch(e){
    if(id!==requestId)return
    data=null
    dispose()
    view.innerHTML=`<div class="card empty">${esc(e.message)}　<button>重试</button></div>`
    $('#view button').onclick=load
  }
}
const jobs={daily_brief:'每日同步',hithink_collect:'同花顺采集',etf_settle_open:'ETF 开盘结算'}
const modal=$('#modal')
let polling,running=false
async function taskStatus(){
  clearTimeout(polling)
  try{
    const s=await api('actions/status')
    const wasRunning=running
    running=s.status==='running'
    $('#tasks').innerHTML=icon('sync')+(running?'执行中…':'同步任务')
    $('#state').textContent=`${jobs[s.action]||''}　${({idle:'空闲',running:'执行中',success:'完成',error:'失败'})[s.status]} · ${s.elapsed_seconds.toFixed(1)} 秒`
    $('#logs').textContent=s.output.join('\n')||'暂无任务输出'
    $('#logs').scrollTop=$('#logs').scrollHeight
    document.querySelectorAll('#jobs button').forEach(b=>b.disabled=running)
    if(wasRunning&&!running){
      if(!draft&&s.status==='success')load()
      if(!modal.open)toast($('#state').textContent)
    }
    if(running)polling=setTimeout(taskStatus,1000)
  }catch(e){$('#state').textContent=e.message}
}
function colors(){
  up=western?'#16a34a':'#dc2626'
  down=western?'#dc2626':'#16a34a'
  document.documentElement.style.setProperty('--up',up)
  document.documentElement.style.setProperty('--down',down)
  $('#colors').innerHTML=icon('up','up')+'涨 '+icon('down','down')+'跌'
  $('#colors').title=western?'绿涨红跌，点击切换':'红涨绿跌，点击切换'
  $('#colors').setAttribute('aria-pressed',western)
}
function init(){
  const shortNames={overview:'总览',crypto:'永续 CTA',etf:'ETF 雷达',pit:'A 股情绪',journal:'复盘日志'}
  $('nav').innerHTML=Object.entries(tabs).map(([id,[name]])=>
    `<a href="#${id}" aria-label="${name}">${icon(id)}<span>${name}</span><span class="short">${shortNames[id]}</span></a>`).join('')
  $('#refresh').innerHTML=icon('refresh')
  $('#refresh').onclick=()=>{if(discard())load()}
  window.onhashchange=()=>{
    if(discard())load()
    else history.replaceState(null,'','#'+tab)
  }
  window.onbeforeunload=e=>{if(draft){e.preventDefault();e.returnValue=true}}
  $('#colors').onclick=()=>{
    western=!western
    localStorage.setItem('ql-colors',western?'western':'cn')
    colors()
    if(data&&tab!=='journal')render()
  }
  $('#close').onclick=()=>modal.close()
  $('#tasks').innerHTML=icon('sync')+'同步任务'
  $('#tasks').onclick=()=>{modal.showModal();taskStatus()}
  $('#jobs').innerHTML=Object.entries(jobs).map(([action,label])=>
    `<button data-job="${action}">${label}${icon('play','blue')}</button>`).join('')
  document.querySelectorAll('[data-job]').forEach(b=>b.onclick=async()=>{
    document.querySelectorAll('[data-job]').forEach(btn=>btn.disabled=true)
    try{await api('actions/run',{action:b.dataset.job})}
    catch(e){$('#logs').textContent=e.message}
    await taskStatus()
  })
  colors()
  load()
  taskStatus()
}
if(document.readyState==='complete')init()
else window.addEventListener('load',init,{once:true})
