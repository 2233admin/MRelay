const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try{
 const page=await browser.newPage({viewport:{width:1024,height:768},hasTouch:true});
 await page.goto(process.env.MR_PEN_URL);
 const state=page.locator('#state');
 await page.getByText('已连接',{exact:true}).waitFor({timeout:7000});
 const rect=await page.locator('canvas').boundingBox();
 assert(Math.abs(rect.width/rect.height-16/9)<0.01);
 await page.mouse.move(rect.x+rect.width*.25,rect.y+rect.height*.25);
 await page.mouse.down();
 await page.mouse.move(rect.x+rect.width*.75,rect.y+rect.height*.75,{steps:10});
 await page.mouse.up();
 await page.getByText('已送入队列',{exact:true}).waitFor({timeout:4000});
 console.log('EDGE CANVAS PASS');
 } finally {await browser.close()}
})().catch(e=>{console.error(e.name);process.exitCode=1})
