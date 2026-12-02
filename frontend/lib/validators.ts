import { z } from "zod";

// Shared by the API routes and the forms (client-side hints use the same rules).

export const emailSchema = z
  .string()
  .trim()
  .toLowerCase()
  .min(1, "Enter your email.")
  .max(254)
  .pipe(z.email("Enter a valid email address."));

export const passwordSchema = z
  .string()
  .min(8, "Use at least 8 characters.")
  .max(128, "Use at most 128 characters.")
  .refine((p) => /[a-zA-Z]/.test(p) && /[0-9]/.test(p), "Use letters and at least one number.");

export const nameSchema = z.string().trim().min(1, "Enter your name.").max(80);

export const signupSchema = z.object({ name: nameSchema, email: emailSchema, password: passwordSchema });

export const loginSchema = z.object({
  email: emailSchema,
  password: z.string().min(1, "Enter your password.").max(128),
});

export const forgotSchema = z.object({ email: emailSchema });

export const resetSchema = z.object({ token: z.string().min(20).max(200), password: passwordSchema });

export const changePasswordSchema = z.object({
  currentPassword: z.string().min(1, "Enter your current password.").max(128),
  newPassword: passwordSchema,
});

export const profileSchema = z.object({ name: nameSchema });

export const conversationPatchSchema = z
  .object({
    title: z.string().trim().min(1, "Title cannot be empty.").max(120).optional(),
    archived: z.boolean().optional(),
  })
  .refine((v) => v.title !== undefined || v.archived !== undefined, "Nothing to update.");

export const chatStreamSchema = z.object({
  conversationId: z.string().min(1).max(40).optional(),
  content: z.string().trim().max(8000).optional(),
  documentName: z.string().min(1).max(300).optional(),
  // Re-ask the last question (replaces the last answer).
  regenerate: z.boolean().optional(),
  // Replace this user message (and everything after it) with `content`.
  editMessageId: z.string().min(1).max(40).optional(),
});

export const feedbackSchema = z.object({
  rating: z.enum(["UP", "DOWN"]).nullable(),
  comment: z.string().trim().max(1000).optional(),
});

export const preferencesSchema = z.object({
  sendOnEnter: z.boolean().optional(),
  showSources: z.boolean().optional(),
  showConfidence: z.boolean().optional(),
  showSteps: z.boolean().optional(),
});

export const settingsPatchSchema = z.object({
  theme: z.enum(["light", "dark", "system"]).optional(),
  preferences: preferencesSchema.optional(),
});

export type Preferences = z.infer<typeof preferencesSchema>;

export const DEFAULT_PREFERENCES: Required<Preferences> = {
  sendOnEnter: true,
  showSources: true,
  showConfidence: true,
  showSteps: true,
};
