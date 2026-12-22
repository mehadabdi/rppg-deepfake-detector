import { finePointer } from "../motion/reduced";

/** Opens the share sheet on a phone and copies the text anywhere else. */
export async function share(text: string, url: string): Promise<"shared" | "copied" | "failed"> {
  if (!finePointer() && "share" in navigator) {
    try {
      await navigator.share({ text, url });
      return "shared";
    } catch (e) {
      if ((e as DOMException).name === "AbortError") return "shared"; // they closed the sheet
    }
  }
  return (await copy(`${text} ${url}`)) ? "copied" : "failed";
}

async function copy(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // some in-app browsers only allow the old way
    const box = document.createElement("textarea");
    box.value = text;
    box.readOnly = true;
    box.style.cssText = "position: fixed; top: 0; opacity: 0";
    document.body.append(box);
    box.select();
    const copied = document.execCommand("copy");
    box.remove();
    return copied;
  }
}
