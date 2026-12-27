import assert from "node:assert/strict";
import test from "node:test";
import { MultiGraph } from "graphology";
import { anchorCommunities, spreadNodes, topicLabelBox, untangleTopic } from "../app/static/graph-spacing.mjs";

test("separate coincident nodes without changing links", () => {
  const graph = new MultiGraph();
  for (const id of ["a", "b", "c"]) graph.addNode(id, { x:0, y:0, size:6 });
  graph.addEdge("a", "b");
  spreadNodes(graph);
  const points = graph.mapNodes((_, point) => point);
  for (const a of points) for (const b of points) {
    if (a !== b) assert.ok(Math.hypot(a.x-b.x, a.y-b.y) > 9);
  }
  assert.equal(graph.size, 1);
});

test("clear a third node from the middle of reciprocal edges", () => {
  const graph = new MultiGraph();
  for (const [id, x] of [["a",-20], ["b",20], ["c",0]]) graph.addNode(id, { x, y:0, size:6 });
  graph.addEdge("a", "b");
  graph.addEdge("b", "a");
  spreadNodes(graph);
  const y = id => graph.getNodeAttribute(id, "y");
  assert.ok(Math.abs(y("c") - (y("a")+y("b"))/2) > 4);
  assert.equal(graph.size, 2);
});

test("position merged communities together without exposing layout links", () => {
  const graph = new MultiGraph();
  for (const label of ["Token", "Token 出海", "TEx"]) graph.addNode(label, {label});
  const local = graph.copy();
  anchorCommunities(local, {shared_term: "token", community_heads: ["TEx", "Token"]});
  assert.ok(local.hasEdge("Token", "Token 出海"));
  assert.ok(local.hasEdge("Token", "TEx"));
  assert.equal(graph.size, 0);
});

test("two crossing pairs keep their endpoints and occupy shorter parallel segments", () => {
  const graph = new MultiGraph();
  for (const [id,x,y] of [["a",0,0],["b",30,20],["c",0,20],["d",30,0]]) {
    graph.addNode(id, {x,y});
  }
  graph.addEdgeWithKey("one","a","b");
  graph.addEdgeWithKey("two","c","d");
  const positions = () => graph.mapNodes((id,{x,y}) => [x,y]).sort();
  const before = positions();
  untangleTopic(graph);
  assert.deepEqual(positions(), before);
  assert.deepEqual(graph.extremities("one"), ["a","b"]);
  assert.deepEqual(graph.extremities("two"), ["c","d"]);
  graph.forEachEdge((id,attrs,from,to,a,b) => {
    assert.ok(a.x === b.x || a.y === b.y);
  });
});

test("hidden mentions cannot move a node off an invisible line in basic mode", () => {
  const graph = new MultiGraph();
  for (const [id,x] of [["a",-24],["b",24],["c",0]]) graph.addNode(id, {x,y:0,size:5});
  graph.addEdge("a","b",{mention:true});
  spreadNodes(graph, false);
  assert.equal(graph.getNodeAttribute("c","y"),0);
  spreadNodes(graph, true);
  assert.ok(Math.abs(graph.getNodeAttribute("c","y")) > 1);
});

test("topic titles stay on screen and avoid occupied space", () => {
  const bounds = {left:2,right:50,top:5,bottom:66};
  const overlap = box => box.left < bounds.right && box.top < bounds.bottom;
  const label = topicLabelBox(bounds,84,300,200,overlap);
  assert.ok(label.left >= 4 && label.top > bounds.bottom);
  assert.ok(label.right <= 296 && label.bottom <= 196);
  assert.equal(topicLabelBox(bounds,84,300,200,()=>true),null);
  assert.equal(topicLabelBox(bounds,340,300,200,()=>false),null);
});

test("topic titles prefer the top center of a group and follow a pan", () => {
  const place = x => topicLabelBox({left:x,right:x+80,top:80,bottom:160},80,500,300,()=>false);
  const label = place(100);
  assert.equal((label.left+label.right)/2,140);
  assert.ok(label.bottom < 80);
  assert.equal(place(160).left-label.left,60);
});
