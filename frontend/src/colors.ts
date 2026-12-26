// One colour per detected item, shared by its box and its row so you can pair them.
const COLORS = ["#2443d6", "#c4236b", "#0b7a5c", "#a85400", "#6b32b8", "#00708f", "#b3261e", "#4f6b00"];

export const colorFor = (index: number) => COLORS[index % COLORS.length];
