/** Open a dialog modally and close it on a click outside its box. */
export function modal(close: () => void) {
  return (node: HTMLDialogElement) => {
    node.showModal();
    // Modal dialogs cover the page, so backdrop clicks target the dialog itself.
    const closeOutside = (event: MouseEvent) => {
      const box = node.getBoundingClientRect();
      const inside =
        event.clientX >= box.left &&
        event.clientX <= box.right &&
        event.clientY >= box.top &&
        event.clientY <= box.bottom;
      if (event.target === node && !inside) {
        close();
      }
    };
    node.addEventListener('click', closeOutside);
    return () => {
      node.removeEventListener('click', closeOutside);
      node.close();
    };
  };
}
