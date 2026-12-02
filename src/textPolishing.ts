export function polishKoreanText(text: string): string {
  const normalized = text.trim().replace(/\s+/g, " ");
  if (!normalized) return "";

  const polished = normalized
    .replace(
      /안녕하세요\s+(?:저|나)\s+(?:제\s+)?이름(?:은|이)?(?:\s+([^\s,.!?]+))?/g,
      (_match, name?: string) => {
        if (!name) return "안녕하세요, 제 이름은";
        const nameEnding = /(?:예요|이에요|입니다|이야|야)$/.test(name) ? "" : "입니다";
        return `안녕하세요, 제 이름은 ${name}${nameEnding}`;
      },
    )
    .replace(/(^| )(?:저|나)\s+(?:제\s+)?이름(?:은|이)?/g, "$1제 이름은")
    .replace(/내\s+이름(?:은|이)?/g, "내 이름은");

  if (/[,，.!?。…]$/.test(polished) || polished.endsWith("은")) return polished;
  return `${polished}.`;
}
