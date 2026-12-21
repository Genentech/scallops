// Let long dotted names (e.g. scallops.io.get_image_spacing) in the navigation wrap
// after "." or "_" instead of in the middle of a word.
document.addEventListener("DOMContentLoaded", () => {
  const links = document.querySelectorAll(".sidebar-tree a.reference, .toc-tree a.reference");
  for (const link of links) {
    const walker = document.createTreeWalker(link, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    for (const node of nodes) {
      const text = node.textContent;
      if (/\s/.test(text.trim()) || !/[._]/.test(text)) continue;
      const fragment = document.createDocumentFragment();
      for (const part of text.split(/(?<=[._])/)) {
        fragment.append(part, document.createElement("wbr"));
      }
      fragment.lastChild.remove();
      node.replaceWith(fragment);
    }
  }
});
