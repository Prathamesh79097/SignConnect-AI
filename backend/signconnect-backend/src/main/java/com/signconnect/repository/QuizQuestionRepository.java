
package com.signconnect.repository;

import java.util.List;

import org.springframework.data.jpa.repository.JpaRepository;

import com.signconnect.entity.QuizQuestion;

public interface QuizQuestionRepository
        extends JpaRepository<QuizQuestion, Long> {

    List<QuizQuestion> findByLessonLessonId(Long lessonId);
}
