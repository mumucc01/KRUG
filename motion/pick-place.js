// One tabletop transfer, followed by a return transfer. Coordinates are metres.
window.KrugMotion = function (scene) {
  'use strict';
  const {sin, cos, atan2, hypot} = Math;
  const Z = [0,0,1], shoulder = [-.405,.08,.333];
  const add = (a,b,s=1) => [a[0]+s*b[0],a[1]+s*b[1],a[2]+s*b[2]];
  const unit = a => {const l=hypot(...a);return a.map(v=>v/l);};
  const cross = ([x,y,z],[i,j,k]) => [y*k-z*j,z*i-x*k,x*j-y*i];
  const dir = a => [cos(a),sin(a),0];
  const frame = (p,x,y,z) => [...x,0,...y,0,...z,0,...p,1];
  const yaw = (p,a) => frame(p,dir(a),[-sin(a),cos(a),0],Z);
  const mix = (a,b,t) => a+(b-a)*t;
  const restAngle = Math.PI/10;
  const armOffset=.0825, upper=.316, lower=.384, wrist=.088;
  const l1=hypot(upper,armOffset), l2=hypot(lower,armOffset);
  const upperAngle=atan2(armOffset,upper), lowerAngle=atan2(armOffset,lower);

  // The supplied wrist mesh includes both pads. Split its triangle groups once,
  // keeping the original normals, so the two jaws can slide independently.
  function splitHand(mesh) {
    const {positions:p,indices:ix}=mesh;
    const groups={flange:[],left:[],right:[]};
    // Flood from below the slide. The palm and fingers overlap in height
    // at their joint, so a simple height cut would leave holes in the palm.
    const fingers=new Uint8Array(p.length/3);
    for(let j=0;j<fingers.length;j++)fingers[j]=Number(p[j*3+2]<-.098);
    let changed=true;
    while(changed){
      changed=false;
      for(let i=0;i<ix.length;i+=3){
        const a=ix[i], b=ix[i+1], c=ix[i+2];
        const count=fingers[a]+fingers[b]+fingers[c];
        if(count===0||count===3)continue;
        fingers[a]=fingers[b]=fingers[c]=1;
        changed=true;
      }
    }
    for(let i=0;i<ix.length;i+=3){
      let group='flange';
      const j=ix[i]*3;
      if(fingers[ix[i]]){
        const side=p[j]*cos(restAngle)+p[j+1]*sin(restAngle);
        group=side<0?'left':'right';
      }
      groups[group].push(ix[i],ix[i+1],ix[i+2]);
    }
    return Object.entries(groups).map(([joint,list])=>({...mesh,joint,indices:new Uint16Array(list)}));
  }
  const meshes=scene.meshes.flatMap(m=>{
    if(m.part==='table')return [];
    if(m.name==='Wrist flange')return splitHand(m);
    if(m.name==='Parallel gripper slide'){
      const positions=m.positions.slice();
      for(let i=0;i<positions.length;i+=3)positions[i]*=1.47;
      return [{...m,positions,joint:'slide'}];
    }
    if(m.part==='cube')return [{...m,joint:'cube'}];
    if(m.name.includes('graphite circular cap'))return [{...m,joint:'cap'}];
    const link=m.name.match(/link[2-7]/);
    return [{...m,joint:link && link[0]}];
  });

  // Solve the elbow-up branch of the Panda linkage. The wrist stays vertical.
  // Each link is a rigid frame, including the eccentric elbow and wrist offsets.
  function solve(hand,angle,opening) {
    const w=add(hand,Z,.250);
    const radial=add(w,shoulder,-1), az=atan2(radial[1],radial[0]);
    const d=dir(az), q=add(w,d,-wrist), D=add(q,shoulder,-1);
    const reach=hypot(...D), h=unit(D);
    const elbow=Math.acos((reach*reach+l1*l1-l2*l2)/(2*l1*reach));
    const shoulderYaw=.58*az, r=dir(shoulderYaw), side=cross(Z,r);
    const proj=hypot(h[0],h[1])*cos(az-shoulderYaw);
    const tilt=Math.asin(cos(elbow+upperAngle)/hypot(proj,h[2]))-atan2(h[2],proj);
    const bend=a=>[cos(a)*r[0],cos(a)*r[1],sin(a)];
    const z3=bend(Math.PI/2-tilt), y3=unit(cross(z3,h)), x3=cross(y3,z3);
    const p3=add(shoulder,z3,upper), p4=add(p3,x3,armOffset);
    const fore=unit(add(q,p4,-1)), z4=y3.map(v=>-v);
    const y4=add(fore.map(v=>v*cos(lowerAngle)),cross(fore,y3),-sin(lowerAngle));
    const y5=unit(cross(Z,y4)), axis=dir(angle);
    const flange=add(w,Z,-.097), rotation=angle-restAngle;
    const tool=dir(rotation-Math.PI/4);
    return {
      link2:frame(shoulder,bend(-tilt),z3.map(v=>-v),side),
      cap:frame(add(shoulder,side,-.058),bend(.45-tilt),bend(.45-tilt+Math.PI/2),side.map(v=>-v)),
      link3:frame(p3,x3,y3,z3),
      link4:frame(p4,cross(y4,z4),y4,z4),
      link5:frame(q,cross(y5,y4),y5,y4),
      link6:frame(q,d,Z,cross(d,Z)),
      link7:frame(w,tool,cross(tool,Z),[0,0,-1]),
      flange:yaw(flange,rotation),
      slide:yaw(add(w,Z,-.164),angle),
      left:yaw(add(flange,axis,-opening),rotation),
      right:yaw(add(flange,axis,opening),rotation)
    };
  }

  // A minimum-jerk ramp gives zero velocity and acceleration at each contact.
  const table=[.092,.249,.065,-.23], basket=[.24,-.24,.082,restAngle];
  const leg=5.2, armSpeed=.648;
  function sample(clock) {
    const phase=(clock*armSpeed+6.73)%(2*leg), returning=phase>=leg, t=phase%leg;
    const from=returning?basket:table, to=returning?table:basket;
    const ramp=(a,b)=>{
      const u=Math.max(0,Math.min(1,(t-a)/(b-a)));
      return u*u*u*(10+u*(6*u-15));
    };
    const transfer=ramp(1.80,3.39), arc=4*transfer*(1-transfer);
    const x=mix(from[0],to[0],transfer)-(returning?.069:.032)*arc;
    const y=mix(from[1],to[1],transfer);
    const angle=mix(from[3],to[3],ramp(1.67,3.47));
    const lift=ramp(1.06,2.44), lower=ramp(2.81,4.07);
    const z=mix(from[2],.339,lift)+.032*arc+(to[2]-.339)*lower;
    // Leave the block on its support while the open jaws retract and approach.
    const clear=(returning?.191:.155)*(1-ramp(.06,.72))+
                (returning?.155:.191)*ramp(4.48,5.17);
    const opening=.0005+.024*(1-ramp(.73,1.01)+ramp(4.12,4.43));
    const pose=solve([x,y,z+clear],angle,opening);
    pose.cube=yaw([x,y,z],angle);
    return pose;
  }
  return {meshes,sample,solve,yaw};
};
