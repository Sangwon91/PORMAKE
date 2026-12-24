// What the elements look like: usual colors, sizes, and the shine of metals.

const table = (text) => text.trim().split(/\s+/);

const SYMBOLS = table(
  "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr " +
  "Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir " +
  "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr ",
);
// The colors of Jmol, https://jmol.sourceforge.net/jscolors.
const COLORS = table(
  "ffffff d9ffff cc80ff c2ff00 ffb5b5 909090 3050f8 ff0d0d 90e050 b3e3f5 ab5cf2 8aff00 bfa6a6 f0c8a0 ff8000 " +
  "ffff30 1ff01f 80d1e3 8f40d4 3dff00 e6e6e6 bfc2c7 a6a6ab 8a99c7 9c7ac7 e06633 f090a0 50d050 c88033 7d80b0 " +
  "c28f8f 668f8f bd80e3 ffa100 a62929 5cb8d1 702eb0 00ff00 94ffff 94e0e0 73c2c9 54b5b5 3b9e9e 248f8f 0a7d8c " +
  "006985 c0c0c0 ffd98f a67573 668080 9e63b5 d47a00 940094 429eb0 57178f 00c900 70d4ff ffffc7 d9ffc7 c7ffc7 " +
  "a3ffc7 8fffc7 61ffc7 45ffc7 30ffc7 1fffc7 00ff9c 00e675 00d452 00bf38 00ab24 4dc2ff 4da6ff 2194d6 267dab " +
  "266696 175487 d0d0e0 ffd123 b8b8d0 a6544d 575961 9e4fb5 ab5c00 754f45 428296 420066 007d00 70abfa 00baff " +
  "00a1ff 008fff 0080ff 006bff 545cf2 785ce3 8a4fe3 a136d4 b31fd4 b31fba b30da6 bd0d87 c70066 ",
);
// Covalent radii in pm (Cordero et al., Dalton Trans. 2008, 2832).
const COVALENT = table(
  "31 28 128 96 84 76 71 66 57 58 166 141 121 111 107 105 102 106 203 176 170 160 153 139 139 132 126 124 132 122 " +
  "122 120 119 120 120 116 220 195 190 175 164 154 147 146 142 139 145 144 142 139 139 138 139 140 244 215 207 " +
  "204 203 201 199 198 198 196 194 192 192 189 190 187 187 175 170 162 151 144 141 136 136 132 145 146 148 140 " +
  "150 150 260 221 215 206 200 196 190 187 180 169 200 200 200 200 200 200 200 ",
).map((radius) => Number(radius) / 100);
// Van der Waals radii in pm (Bondi, J. Phys. Chem. 1964, 68, 441; where that has
// none, Alvarez, Dalton Trans. 2013, 42, 8617).
const VAN_DER_WAALS = table(
  "120 140 182 153 192 170 155 152 147 154 227 173 184 210 180 180 175 188 275 231 258 246 242 245 245 244 240 " +
  "163 140 139 187 211 185 190 185 202 303 249 275 252 256 245 244 246 244 163 172 158 193 217 206 206 198 216 " +
  "343 249 298 288 292 295 200 290 287 283 279 287 281 283 279 280 274 263 253 257 249 248 241 175 166 155 196 " +
  "202 207 197 202 220 348 283 280 293 288 186 282 281 283 305 340 305 270 200 200 200 200 ",
).map((radius) => Number(radius) / 100);

const INDEX = new Map(SYMBOLS.map((symbol, i) => [symbol, i]));
const NONMETALS = new Set(table("H He B C N O F Ne Si P S Cl Ar Ge As Se Br Kr Te I Xe At Rn"));

// How much of red, green and blue daylight polished metals reflect, calculated
// from measured optical constants: Johnson and Christy, Phys. Rev. B 1972, 6,
// 4370 and 1974, 9, 5056; Rakic, Appl. Opt. 1995, 34, 4755 for Al; Rakic et al.,
// Appl. Opt. 1998, 37, 5271 for W and Pt; Hagemann et al., J. Opt. Soc. Am. 1975,
// 65, 742 for Mg; Querry, report CRDEC-CR-88009, 1987 for Zn and Zr.
const REFLECTANCE = {
  Mg: [0.96, 0.95, 0.95], Al: [0.91, 0.92, 0.92], Ti: [0.62, 0.58, 0.54], V: [0.52, 0.53, 0.57],
  Cr: [0.55, 0.56, 0.55], Mn: [0.60, 0.57, 0.54], Fe: [0.53, 0.51, 0.49], Co: [0.68, 0.66, 0.62],
  Ni: [0.70, 0.64, 0.56], Cu: [0.93, 0.62, 0.52], Zn: [0.74, 0.77, 0.77], Zr: [0.58, 0.57, 0.53],
  Pd: [0.73, 0.70, 0.65], Ag: [0.99, 0.98, 0.98], W: [0.51, 0.50, 0.48], Pt: [0.68, 0.64, 0.58],
  Au: [1.00, 0.73, 0.36],
};

const UNKNOWN = { color: "#ff1493", covalent: 0.8, vanDerWaals: 1.8, isMetal: false, reflectance: null };

export function elementOf(symbol) {
  const i = INDEX.get(symbol);
  if (i === undefined) return { symbol, ...UNKNOWN };
  return {
    symbol,
    color: `#${COLORS[i]}`,
    covalent: COVALENT[i],
    vanDerWaals: VAN_DER_WAALS[i],
    isMetal: !NONMETALS.has(symbol),
    reflectance: REFLECTANCE[symbol] ?? null,
  };
}
