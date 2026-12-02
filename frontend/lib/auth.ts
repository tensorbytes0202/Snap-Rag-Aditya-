import "server-only";

import bcrypt from "bcryptjs";
import { createHash, randomBytes } from "node:crypto";

const BCRYPT_COST = 12;

export const hashPassword = (password: string) => bcrypt.hash(password, BCRYPT_COST);

export const verifyPassword = (password: string, hash: string) => bcrypt.compare(password, hash);

// A real bcrypt hash of a random value, compared against when the email is
// unknown so "no such user" and "wrong password" take the same time.
export const DUMMY_HASH = bcrypt.hashSync(randomBytes(16).toString("hex"), BCRYPT_COST);

export const sha256 = (value: string) => createHash("sha256").update(value).digest("hex");

export const newResetToken = () => randomBytes(32).toString("hex");
